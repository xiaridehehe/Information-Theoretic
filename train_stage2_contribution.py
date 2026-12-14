"""Train or evaluate online-contribution Stage 2 on MRNet Global-ResNet."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

from PIL import Image as _pillow_image
import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.mrnet_multilabel import DEFAULT_DATA_ROOT, MRNetDataset, read_records, split_records
from data.packed_views import collate_packed_views
from stage2 import fit_anchors
from stage2_contribution import ALIASES, EXPERIMENTS, ContributionStage2
from train_stage1 import DISEASES, auc_by_label, format_score, write_metrics
from train_stage2 import PLANES, DisentangleAdapter, cache_split


CONFIG = Path(__file__).with_name("stage2_contribution.yaml")


def compare_results(paths, output, bootstrap, seed):
    """Paired, patient-aligned comparison of saved standalone test predictions."""
    from types import SimpleNamespace
    from validate_view_contribution import classify_report, write_csv

    data, ids, labels = {}, None, None
    for index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as archive:
            patients = archive["patient_ids"]
            if tuple(archive["classes"]) != DISEASES or len(set(patients)) != len(patients):
                raise ValueError(f"{path}: unexpected labels or duplicate patient IDs")
            if ids is None:
                ids, labels = patients, archive["labels"]
            if len(patients) != len(ids) or set(patients) != set(ids):
                raise ValueError(f"{path}: test patient sets differ")
            index_by_patient = {patient: i for i, patient in enumerate(patients)}
            order = [index_by_patient[patient] for patient in ids]
            np.testing.assert_array_equal(archive["labels"][order], labels)
            name = "logits_full" if index == 0 else f"logits_{path.parent.name}"
            if name in data:
                raise ValueError("Use distinct evaluation directory names")
            data[name] = archive["logits"][order]
    rows, pairs = classify_report(SimpleNamespace(bootstrap=bootstrap, seed=seed), labels, data)
    for row in rows:
        if row["condition"] == "full":
            row["condition"] = paths[0].parent.name
    for row in pairs:
        for key in ("condition_a", "condition_b"):
            if row[key] == "full":
                row[key] = paths[0].parent.name
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "auc.csv", rows)
    write_csv(output / "paired_auc_differences.csv", pairs)


def settings(path, parser, default_config=CONFIG):
    config = yaml.safe_load(default_config.read_text(encoding="utf-8"))
    if path:
        override = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(override, dict) or override.keys() - config.keys():
            parser.error("configuration contains unsupported keys")
        config.update(override)
    config["experiment"] = ALIASES.get(config["experiment"], config["experiment"])
    for key, value in config.items():
        if key in ("experiment", "prediction_mode", "backbone_mode"):
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            parser.error(f"{key} must be finite and nonnegative")
    counts = ("prototype_samples", "contribution_ramp", "epochs", "batch_size", "feature_batch_size")
    if (any(type(config[k]) is not int or not config[k] for k in counts)
            or any(type(config[k]) is not int for k in ("workers", "seed", "contribution_warmup"))):
        parser.error("invalid integer configuration")
    if (config["contribution_ema_beta"] >= 1 or any(config[k] <= 0 for k in (
            "eps", "ridge_gamma", "learning_rate", "backbone_learning_rate", "contribution_temperature",
            "contribution_rms_min"))):
        parser.error("invalid EMA, learning rate, ridge, or contribution scale configuration")
    return config


def image_batches(records, root, size, config, shuffle=False):
    return DataLoader(MRNetDataset(records, root, size), batch_size=config["feature_batch_size"],
                      num_workers=config["workers"], shuffle=shuffle, collate_fn=collate_packed_views)


def features(backbone, batches, device, live, ids):
    for batch in batches:
        if live:
            slices, counts, labels, patients = batch
            output = backbone(slices.to(device), counts)
            specific = torch.stack([output["specific"][v] for v in PLANES], dim=1)
            yield output["global_shared"], specific, output["base_logits"], labels.to(device), patients
        else:
            shared, specific, _, _, labels, indices = batch
            shared = shared.to(device)
            yield shared, specific.to(device), backbone.shared_classifier(shared), labels.to(device), ids[indices.numpy()]


def run_epoch(model, backbone, batches, device, live, ids, diseases, output, split, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    cross_attention = getattr(model, "architecture", None) == "intra_view_cross_attention"
    collected, sums, patients = {}, {}, []
    with torch.set_grad_enabled(training):
        for shared, specific, base, labels, batch_ids in features(backbone, batches, device, live, ids):
            result = model(shared, specific, base)
            if training:
                loss, raw, weighted, extra = model.training_objective(shared, base, labels, result, epoch)
                optimizer.zero_grad(set_to_none=True)
            else:
                loss = F.binary_cross_entropy_with_logits(result["logits"], labels)
                raw, weighted, extra = {"classification": loss}, {}, {}
                if cross_attention:
                    extra = model.evaluation_diagnostics(shared, base, labels, result)
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite {split} loss at epoch {epoch}")
            if training:
                loss.backward()
                optimizer.step()
            metrics = {"loss/total": loss, **{f"loss/raw/{k}": v for k, v in raw.items()},
                       **{f"loss/weighted/{k}": v for k, v in weighted.items()}}
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.) + value.item() * len(labels)
            outputs = {k: result[k] for k in ("logits", "shared_only", "specific_only")}
            if cross_attention:
                attention = result["attention"].detach()
                entropy = -torch.special.xlogy(attention, attention).sum(dim=-1)
                unit = F.normalize(result["attended"].detach(), dim=-1, eps=model.eps)
                outputs.update(attention=attention, attention_entropy=entropy,
                               rank_scores=result["rank_scores"],
                               attended_disease_cosine=torch.einsum("bivd,bjvd->bijv", unit, unit))
            else:
                outputs["gates"] = result["gates"]
            for key, value in dict(outputs, labels=labels, **extra).items():
                collected.setdefault(key, []).append(value.detach().float().cpu().numpy())
            patients.extend(batch_ids)
    data = {key: np.concatenate(parts) for key, parts in collected.items()}
    metrics = {k: v / len(patients) for k, v in sums.items()}
    aucs = {}
    for branch, key in (("final", "logits"), ("shared", "shared_only"), ("specific", "specific_only")):
        aucs[branch] = auc_by_label(data["labels"], data[key])
        metrics.update({f"auc/{branch}/{k}": v for k, v in aucs[branch].items()})
    score_name = "semantic_match" if cross_attention else "gate"
    view_scores = data["rank_scores" if cross_attention else "gates"]
    metrics[f"{score_name}/saturated"] = float(((view_scores < .05) | (view_scores > .95)).mean())
    metrics[f"{score_name}/near_equal"] = float((np.ptp(view_scores, axis=-1) <= .05).mean())
    mu = model.mean_encoder(model.class_ids).detach().cpu()
    unit = F.normalize(mu, dim=1)
    cosine = (unit @ unit.T).numpy()
    for i, disease in enumerate(diseases):
        if "online_hard_multipliers" in data:
            for label, subset in ((1, "positive"), (0, "negative")):
                values = data["online_hard_multipliers"][data["labels"][:, i] == label, i]
                metrics[f"online_hard/mean_multiplier/{disease}/{subset}"] = (
                    float(values.mean()) if len(values) else None)
        for j, plane in enumerate(PLANES):
            series = [(score_name, view_scores), ("contribution", data.get("contribution"))]
            if cross_attention:
                series.append(("attention_entropy", data["attention_entropy"]))
                for token, mean in enumerate(data["attention"][:, i, j].mean(axis=0)):
                    metrics[f"attention/mean/{disease}/{plane}/token_{token}"] = float(mean)
                for other in range(i + 1, len(diseases)):
                    metrics[f"attention/disease_cosine/{disease}/{diseases[other]}/{plane}"] = float(
                        data["attended_disease_cosine"][:, i, other, j].mean())
            for key, value in series:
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
            metrics[f"prototype/cosine/{disease}/{diseases[j]}"] = float(cosine[i, j])
        if model.classification == "residual":
            a, b = (aucs[branch][disease] for branch in ("final", "shared"))
            metrics[f"auc/final_minus_shared/{disease}"] = a - b if a is not None and b is not None else None
            for branch in ("shared_only", "specific_only"):
                values = data[branch][:, i]
                metrics[f"logit/abs_mean/{branch}/{disease}"] = float(abs(values).mean())
                metrics[f"logit/std/{branch}/{disease}"] = float(values.std())
            y = data["labels"][:, i]
            improvements = (np.logaddexp(0, data["shared_only"][:, i]) - y * data["shared_only"][:, i]
                            - np.logaddexp(0, data["logits"][:, i]) + y * data["logits"][:, i])
            metrics[f"residual/improved/{disease}"] = float((improvements > 0).mean())
            metrics[f"residual/harmed/{disease}"] = float((improvements < 0).mean())
    print(f"Epoch {epoch} | {split} | " + " ".join(f"{k}={v:.5f}" for k, v in metrics.items()
                                                    if k.startswith(("loss/total", "loss/raw/"))), flush=True)
    for disease in (*diseases, "Mean AUC"):
        print(f"  {disease:15} " + " ".join(f"{k}={format_score(v[disease])}" for k, v in aucs.items()), flush=True)
    for disease in diseases:
        gate_summary = " ".join(f"{v}={metrics[f'{score_name}/mean/{disease}/{v}']:.3f}" for v in PLANES)
        diagnostic = ""
        if "contribution" in data:
            phi = " ".join(f"{v}={metrics[f'contribution/mean/{disease}/{v}']:+.4f}" for v in PLANES)
            pair_count = metrics[f"contribution/valid_pairs/{disease}"]
            agreement = format_score(metrics[f"contribution/rank_agreement/{disease}"])
            diagnostic = f" | phi {phi} | pairs={pair_count} agreement={agreement}"
        label = score_name if cross_attention else "gates"
        print(f"  {disease:15} {label} {gate_summary}{diagnostic}", flush=True)
    archive = "attention" if cross_attention else "gates"
    legacy = {} if cross_attention else {"weights": view_scores}
    np.savez_compressed(output / f"{split}_{epoch:03d}_{archive}.npz", patient_ids=patients,
                        classes=diseases, planes=PLANES, prototype_mu=mu.numpy(), **legacy,
                        prototype_cosine=cosine, contribution_ema=model.contribution_ema.cpu().numpy(), **data)
    return metrics


def main(*, model_type=ContributionStage2, default_config=CONFIG, variant=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--experiment", choices=(variant,) if variant else (*EXPERIMENTS, *ALIASES))
    parser.add_argument("--prediction-mode", choices=("shared_concat", "residual"))
    parser.add_argument("--backbone-mode", choices=("frozen", "finetune"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--compare-results", nargs="+", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = settings(args.config, parser, default_config)
    if args.compare_results:
        if len(args.compare_results) < 2 or args.bootstrap < 1:
            parser.error("--compare-results requires two or more test archives and a positive bootstrap count")
        compare_results(args.compare_results, args.output, args.bootstrap, config["seed"])
        return
    if args.stage1_checkpoint is None:
        parser.error("--stage1-checkpoint is required for training and evaluation")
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
    for key in ("experiment", "prediction_mode", "backbone_mode"):
        option = getattr(args, key)
        if option is not None and not (variant and key == "experiment"):
            option = ALIASES.get(option, option)
            if saved is not None and option != config[key]:
                parser.error(f"--{key.replace('_', '-')} must match the checkpoint")
            config[key] = option
    if config["experiment"] not in EXPERIMENTS or config["backbone_mode"] not in ("frozen", "finetune"):
        parser.error("invalid experiment or backbone mode")
    config["prediction_mode"] = config["prediction_mode"] or EXPERIMENTS[config["experiment"]][0]
    if config["prediction_mode"] not in ("shared_concat", "residual"):
        parser.error("invalid prediction mode")
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        config["feature_batch_size" if config["backbone_mode"] == "finetune" else "batch_size"] = args.batch_size
    torch.manual_seed(config["seed"])
    device = torch.device(args.device)
    reference = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
    if (reference["config"].get("shared_mode") != "global"
            or reference["config"].get("teacher_model") != "resnet18"):
        parser.error("use the label-free Global-ResNet Stage 1 checkpoint")
    size = reference["size"]
    backbone = DisentangleAdapter(reference, load_weights=saved is None).eval().requires_grad_(False).to(device)
    del reference
    model = model_type(len(DISEASES), 512, config).to(device)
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
        if live:
            del cached_train
            for module in (backbone.shared_encoders, backbone.specific_encoders, backbone.fusions):
                module.requires_grad_(True)
            train_batches = image_batches(train, args.data_root, size, config, shuffle=True)
        else:
            train_batches = DataLoader(cached_train, batch_size=config["batch_size"], shuffle=True)
        if model.classification == "residual":
            backbone.shared_classifier.requires_grad_(True)
        groups = [{"params": model.parameters()}]
        if live:
            encoder_params = [p for name, p in backbone.named_parameters()
                              if p.requires_grad and not name.startswith("shared_classifier.")]
            groups.append({"params": encoder_params, "lr": config["backbone_learning_rate"]})
        if model.classification == "residual":
            groups.append({"params": backbone.shared_classifier.parameters()})
        optimizer = torch.optim.Adam(groups, lr=config["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    if live:
        test_batches = image_batches(test, args.data_root, size, config)
    else:
        cached_test, test_ids = cache_split(backbone, test, args.data_root, size, config, device)
        test_batches = DataLoader(cached_test, batch_size=config["batch_size"])
    counts = {mode: len(DISEASES) * (512 * (4 if mode == "shared_concat" else 3) + 1)
              + (len(DISEASES) * 513 if mode == "residual" else 0)
              for mode in ("shared_concat", "residual")}
    variant_info = {}
    if variant:
        variant_info = dict(variant=variant, architecture=model.architecture,
                            added_parameters=sum(p.numel() for p in model.token_maps.parameters()),
                            stage2_parameters=sum(p.numel() for p in model.parameters()))
    (args.output / "run_config.yaml").write_text(yaml.safe_dump(dict(config, input_size=size, head_parameters=counts,
                                                                   **variant_info)),
                                                 encoding="utf-8")
    print(f"{variant or config['experiment']} | {model.classification} | {config['backbone_mode']} | head parameters {counts}",
          flush=True)
    if variant:
        print(f"Token maps add {variant_info['added_parameters']:,} parameters", flush=True)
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
                             planes=PLANES, gate_mode=model.architecture if variant else "dot",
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
