"""Train clinical-prior prototype ablations on the unchanged E5 no-mask backbone."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

from PIL import Image as _pillow_image
import numpy as np
import torch
import yaml
from train_global_resnet_contribution_clinical_ca import diagnostics
from train_global_resnet_contribution_clinical_bi import gradient_norms
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from data.mrnet_multilabel import DEFAULT_DATA_ROOT, read_records, split_records
from global_resnet_contribution_clinical import VIEWS
from global_resnet_contribution_clinical_lowdim_bi import LowDimClinicalBI, INTERACTION_DIMS, INTERVENTIONS, MODES
from stage2 import fit_anchors
from train_stage1 import DISEASES, auc_by_label, format_score, write_metrics
from train_stage2 import PLANES, DisentangleAdapter, cache_split
from train_stage2_contribution import features, image_batches

CONFIG = Path(__file__).with_name("stage2_clinical_e5_lowdim_bi.yaml")


def run_epoch(model, backbone, batches, device, live, ids, diseases, output, split, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    collected, sums, patients = {}, {}, []
    peaks = {}
    with (output / f"{split}_{epoch:03d}_memory.csv").open("x", newline="") as memory_file, torch.set_grad_enabled(training):
        writer = csv.writer(memory_file)
        writer.writerow(("batch", "exams", "stage", "start_allocated_MiB", "peak_allocated_MiB",
                         "peak_above_start_MiB", "peak_reserved_MiB"))
        for batch_index, batch in enumerate(batches):
            model.memory_stats = {}
            if training:
                optimizer.zero_grad(set_to_none=True)
            with model.measure("feature_extraction"):
                shared, specific, base, labels, batch_ids = next(features(backbone, [batch], device, live, ids))
            result = model(shared, specific, base)
            if training:
                loss, raw, weighted, extra = model.training_objective(shared, base, labels, result, epoch)
            else:
                loss = F.binary_cross_entropy_with_logits(result["logits"], labels)
                raw, weighted = {"classification": loss}, {}
                extra = model.evaluation_diagnostics(shared, base, labels, result)
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite {split} loss at epoch {epoch}")
            gradients = {}
            if training:
                with model.measure("backward"):
                    loss.backward()
                gradients = gradient_norms(model)
                optimizer.step()
            metrics = {**gradients, "loss/total": loss, **{f"loss/raw/{k}": v for k, v in raw.items()},
                       **{f"loss/weighted/{k}": v for k, v in weighted.items()}}
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.) + value.item() * len(labels)
            outputs = {k: result[k] for k in ("logits", "shared_only", "specific_only")}
            unit_features = F.normalize(result["features"].detach(), dim=-1, eps=model.eps)
            outputs.update(rank_scores=result["rank_scores"],
                           interaction_l2=result["product"].detach().norm(dim=-1),
                           residual_value_ratio=result["residual"].detach().norm(dim=-1)
                           / result["values"].detach().norm(dim=-1)[:, None].clamp_min(model.eps),
                           disease_cosine=torch.einsum("bcvd,bjvd->bcjv", unit_features, unit_features))
            outputs["effective_mu"] = result["mu"].expand(len(labels), -1, -1)
            if "clinical_loss" in result:
                sums["clinical/consistency"] = (sums.get("clinical/consistency", 0.)
                                                 + result["clinical_loss"].item() * len(labels))
            for key, value in dict(outputs, labels=labels, **extra).items():
                collected.setdefault(key, []).append(value.detach().float().cpu().numpy())
            patients.extend(batch_ids)
            for stage, values in model.memory_stats.items():
                mib = [n / (1024 ** 2) for n in values]
                writer.writerow((batch_index, len(labels), stage, *mib))
                for name, number in zip(("peak_allocated_MiB", "peak_above_start_MiB"), mib[1:3]):
                    key = f"memory/{stage}/{name}"
                    peaks[key] = max(peaks.get(key, 0.), number)
            # Drop batch outputs (including unconsumed diagnostic branches) before encoding the next batch.
            del result, outputs, raw, weighted, extra, metrics, loss, shared, specific, base, unit_features, value
    model.memory_stats = None
    data = {key: np.concatenate(parts) for key, parts in collected.items()}
    metrics = {k: v / len(patients) for k, v in sums.items()}
    metrics.update(peaks)
    if peaks:
        print(f"Epoch {epoch} | {split} | CUDA {peaks}", flush=True)
    aucs = {}
    for branch, key in (("final", "logits"), ("shared", "shared_only"), ("specific", "specific_only")):
        aucs[branch] = auc_by_label(data["labels"], data[key])
        metrics.update({f"auc/{branch}/{k}": v for k, v in aucs[branch].items()})
    view_scores = data["rank_scores"]
    metrics["semantic_match/near_endpoint"] = float((np.abs(view_scores) > .95).mean())
    metrics["semantic_match/near_equal"] = float((np.ptp(view_scores, axis=-1) <= .05).mean())
    mu = torch.from_numpy(data["effective_mu"])
    unit = F.normalize(mu, dim=-1)
    cosine = (unit @ unit.transpose(1, 2)).mean(0).numpy()
    # Preserve E5's epoch-end encoder diagnostics alongside the effective means
    # that produced each patient's interaction features during this pass.
    base_mu = model.mean_encoder(model.class_ids).detach().cpu()
    base_unit = F.normalize(base_mu, dim=-1)
    base_cosine = (base_unit @ base_unit.T).numpy()
    diagnostics(data, model, metrics)
    for i, disease in enumerate(diseases):
        for j, plane in enumerate(PLANES):
            for key, value in (("semantic_match", view_scores), ("interaction_l2", data["interaction_l2"]), ("residual_value_ratio", data["residual_value_ratio"]), ("contribution", data.get("contribution"))):
                if value is not None:
                    vector = value[:, i, j]
                    for name, func in (("mean", np.mean), ("median", np.median), ("std", np.std),
                                       ("q25", lambda x: np.quantile(x, .25)), ("q75", lambda x: np.quantile(x, .75))):
                        metrics[f"{key}/{name}/{disease}/{plane}"] = float(func(vector))
        if "valid_pairs" in data:
            valid = data["valid_pairs"][:, i].sum()
            metrics[f"contribution/valid_pairs/{disease}"] = int(valid)
            metrics[f"contribution/valid_ratio/{disease}"] = float(valid / (3 * len(patients)))
            metrics[f"contribution/rank_agreement/{disease}"] = float(data["pair_agreement"][:, i].sum() / valid) if valid else None
            rms = (model.contribution_ema[i] + model.eps).sqrt().clamp_min(model.config["contribution_rms_min"])
            metrics[f"contribution/rms/{disease}"] = float(rms)
            metrics[f"contribution/empty_branch_abs_mean/{disease}"] = float(abs(data["empty_branch"][:, i]).mean())
        for j in range(i + 1, len(diseases)):
            for v, plane in enumerate(PLANES):
                metrics[f"features/cosine/{disease}/{diseases[j]}/{plane}"] = float(data["disease_cosine"][:, i, j, v].mean())
            metrics[f"prototype/cosine/{disease}/{diseases[j]}"] = float(base_cosine[i, j])
            metrics[f"prototype/effective_cosine/{disease}/{diseases[j]}"] = float(cosine[i, j])
    print(f"Epoch {epoch} | {split} | " + " ".join(f"{k}={v:.5f}" for k, v in metrics.items()
                                                    if k.startswith(("loss/", "clinical/consistency", "gradient/"))), flush=True)
    print("  " + " ".join(f"{key}={metrics['classification/' + key]:.5f}"
                          for key in ("Macro AUC", "mAP", "Macro F1", "Micro F1")
                          if metrics["classification/" + key] is not None), flush=True)
    for disease in (*diseases, "Mean AUC"):
        print(f"  {disease:15} " + " ".join(f"{k}={format_score(v[disease])}" for k, v in aucs.items()), flush=True)
    for disease in diseases:
        match_summary = " ".join(f"{v}={metrics[f'semantic_match/mean/{disease}/{v}']:.3f}" for v in PLANES)
        diagnostic = ""
        if "contribution" in data:
            phi = " ".join(f"{v}={metrics[f'contribution/mean/{disease}/{v}']:+.4f}" for v in PLANES)
            pair_count = metrics[f"contribution/valid_pairs/{disease}"]
            agreement = format_score(metrics[f"contribution/rank_agreement/{disease}"])
            diagnostic = f" | phi {phi} | pairs={pair_count} agreement={agreement}"
        clinical = format_score(metrics.get(f"clinical/rank_agreement/{disease}"))
        print(f"  {disease:15} semantic match {match_summary}{diagnostic} | clinical agreement={clinical}", flush=True)
        for key in ("interaction_l2", "residual_value_ratio"):
            print(f"    {key}: " + " ".join(f"{v}={metrics[f'{key}/mean/{disease}/{v}']:.4f}" for v in PLANES))
        for key, value in metrics.items():
            if key.startswith(f"features/cosine/{disease}/"):
                print(f"    {key}={value:.4f}")
    np.savez_compressed(output / f"{split}_{epoch:03d}_bilinear.npz", patient_ids=patients,
                        classes=diseases, planes=PLANES, prototype_mu=base_mu.numpy(),
                        prototype_cosine=base_cosine, effective_cosine=cosine,
                        contribution_ema=model.contribution_ema.cpu().numpy(), **data)
    return metrics


def main(*, evaluate_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prototype-mode", "--prototype_mode", choices=MODES)
    parser.add_argument("--config", type=Path, help="YAML overrides for clinical settings")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path, default=Path("runs/global-resnet/best.pt"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--evaluate", type=Path, required=evaluate_only)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--intervention", choices=INTERVENTIONS, default="full")
    parser.add_argument("--interaction-dim", "--interaction_dim", choices=INTERACTION_DIMS, type=int)
    args = parser.parse_args()
    if not args.evaluate and args.intervention != "full":
        parser.error("--intervention requires --evaluate")
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if args.config:
        overrides = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        allowed = {"prototype_mode", "clinical_prior", "alpha", "lambda_clinical", "interaction_alpha",
                   "interaction_layer_norm", "lambda_contrib", "interaction_dim"}
        if not isinstance(overrides, dict) or any(k not in config or (k not in allowed and v != config[k])
                                                  for k, v in overrides.items()):
            parser.error("Only clinical, bilinear and Shapley weight settings may be overridden")
        config.update(overrides)
    if args.interaction_dim is not None:
        config["interaction_dim"] = args.interaction_dim
    if args.prototype_mode:
        config["prototype_mode"] = args.prototype_mode
    for key in ("alpha", "lambda_clinical", "lambda_contrib"):
        if not math.isfinite(config[key]) or config[key] < 0:
            parser.error(f"{key} must be finite and nonnegative")
    variant = "clinical_e5_no_mask_lowdim_bi"
    digest = hashlib.sha256()
    with args.stage1_checkpoint.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    fingerprint = digest.hexdigest()
    saved = torch.load(args.evaluate, map_location="cpu", weights_only=True) if args.evaluate else None
    if saved is not None:
        if saved.get("variant") != variant:
            parser.error("checkpoint belongs to a different Stage 2 training entrypoint")
        if saved["stage1_sha256"] != fingerprint or tuple(saved["classes"]) != DISEASES:
            parser.error("checkpoint requires the original Global-ResNet Stage 1 and MRNet label ordering")
        config = saved["config"]
        if args.interaction_dim is not None and args.interaction_dim != config["interaction_dim"]:
            parser.error("--interaction-dim must match the checkpoint")
    if args.evaluate and (args.config or (args.prototype_mode and args.prototype_mode != config["prototype_mode"])):
        parser.error("Evaluation restores the checkpoint configuration")
    if args.output is None:
        suffix = "-" + args.intervention + "-eval" if args.evaluate else ""
        args.output = Path("runs") / (f"clinical-lowdim-BI{config['interaction_dim']}-E5-no-mask-" + config["prototype_mode"] + suffix)
    torch.manual_seed(config["seed"])
    device = torch.device(args.device)
    reference = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
    if (reference["config"].get("shared_mode") != "global"
            or reference["config"].get("teacher_model") != "resnet18"):
        parser.error("use the label-free Global-ResNet Stage 1 checkpoint")
    size = reference["size"]
    backbone = DisentangleAdapter(reference, load_weights=saved is None).eval().requires_grad_(False).to(device)
    del reference
    model = LowDimClinicalBI(len(DISEASES), 512, config).to(device)
    model.intervention = args.intervention
    train, test = split_records(read_records(args.metadata or args.data_root / "MRNet_Multilabel_Metadata.xlsx"))
    args.output.mkdir(parents=True, exist_ok=False)
    live = config["backbone_mode"] == "finetune"
    train_ids = test_ids = None
    if saved is not None:
        backbone.load_state_dict(saved["backbone"])
        model.load_state_dict(saved["model"])
        model.contribution_ema.copy_(saved["contribution_ema"])
    else:
        cached_train, train_ids = cache_split(backbone, train, args.data_root, size, config, device)
        fit_anchors(model, cached_train.tensors[0], cached_train.tensors[4], config["ridge_gamma"])
        model.fit_reference(cached_train.tensors[1], cached_train.tensors[4])
        del cached_train
        for module in (backbone.shared_encoders, backbone.specific_encoders, backbone.fusions):
            module.requires_grad_(True)
        train_batches = image_batches(train, args.data_root, size, config, shuffle=True)
        encoder_params = [p for p in backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam([{"params": model.parameters()},
                                      {"params": encoder_params, "lr": config["backbone_learning_rate"]}],
                                     lr=config["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    test_batches = image_batches(test, args.data_root, size, config)
    variant_info = dict(variant=variant, intervention=args.intervention, clinical_view_order=list(VIEWS),
                        clinical_channels=model.widths if model.mode != "baseline" else None)
    (args.output / "run_config.yaml").write_text(yaml.safe_dump(dict(config, input_size=size, **variant_info)),
                                                encoding="utf-8")
    if saved is None:
        print("Each epoch evaluates the MRNet workbook test split and uses its Final Mean AUC to select best.pt.",
              flush=True)
    best = -float("inf")
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as file, SummaryWriter(
        str(args.output / "tensorboard")
    ) as tb:
        writer = csv.writer(file)
        writer.writerow(("epoch", "split", "metric", "value"))
        for epoch in ([saved["epoch"]] if saved is not None else range(1, config["epochs"] + 1)):
            if saved is None:
                metrics = run_epoch(model, backbone, train_batches, device, live, train_ids, DISEASES,
                                    args.output, "train", epoch, optimizer)
                write_metrics(writer, tb, metrics, "train", epoch)
            metrics = run_epoch(model, backbone, test_batches, device, live, test_ids, DISEASES,
                                args.output, "test", epoch)
            write_metrics(writer, tb, metrics, "test", epoch)
            file.flush()
            tb.flush()
            if saved is None:
                scheduler.step()
                state = dict(model=model.state_dict(), backbone=backbone.state_dict(),
                             contribution_ema=model.contribution_ema.cpu(), config=config,
                             optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                             stage1_sha256=fingerprint, epoch=epoch, size=size, classes=DISEASES,
                             planes=PLANES, gate_mode=model.architecture,
                             experiment=config["experiment"],
                             fusion=model.classification, validation=metrics,
                             best_selection_metric="auc/final/Mean AUC", **variant_info)
                torch.save(state, args.output / "last.pt")
                score = metrics["auc/final/Mean AUC"]
                if score is not None and score > best:
                    best = score
                    torch.save(state, args.output / "best.pt")
                    print(f"Saved best.pt at epoch {epoch} | test Final Mean AUC={best:.5f}", flush=True)


if __name__ == "__main__":
    main()
