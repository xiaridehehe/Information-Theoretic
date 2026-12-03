"""Train Stage 2 using a deterministic cache of frozen exam features."""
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
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from data.mrnet_multilabel import DEFAULT_DATA_ROOT, MRNetDataset, read_records, split_records
from data.packed_views import collate_packed_views
from stage1 import Stage1Model
from stage2 import Stage2Model, fit_anchors, frozen_features, stage2_losses
from train_stage1 import DISEASES, auc_by_label, format_score, write_metrics

PLANES = ("ax", "cor", "sag")
DIRECT_EXPERIMENTS = ("specific_only", "shared_concat")
DEFAULT_CONFIG = Path(__file__).with_name("stage2.yaml")


def read_config(path, parser):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path:
        extra = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(extra, dict) or extra.keys() - config.keys():
            parser.error("config must use keys from stage2.yaml")
        config.update(extra)
    if type(config["freeze_stage1"]) is not bool:
        parser.error("freeze_stage1 must be a boolean")
    for name, value in config.items():
        if name == "freeze_stage1":
            continue
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            parser.error(f"{name} must be finite and nonnegative")
        if name in ("epochs", "batch_size", "feature_batch_size", "prototype_samples", "workers", "seed"):
            if type(value) is not int or (value == 0 and name not in ("workers", "seed")):
                parser.error(f"invalid integer value for {name}")
        if name in ("ridge_gamma", "eps", "learning_rate") and value == 0:
            parser.error(f"{name} must be positive")
    return config


@torch.no_grad()
def cache_split(stage1, records, root, size, config, device):
    loader = DataLoader(MRNetDataset(records, root, size), batch_size=config["feature_batch_size"],
                        num_workers=config["workers"], collate_fn=collate_packed_views)
    features, patients = [], []
    for slices, counts, labels, ids in loader:
        output = frozen_features(stage1, slices.to(device), counts, PLANES)
        features.append((*[tensor.cpu() for tensor in output], labels))
        patients.extend(ids)
    columns = [torch.cat(column) for column in zip(*features)]
    return TensorDataset(*columns, torch.arange(len(patients))), np.asarray(patients, dtype=str)


def online_features(stage1, loader, device, patients, reference=None, shared_only=False):
    id_to_index = {patient: i for i, patient in enumerate(patients)}
    for slices, counts, labels, ids in loader:
        indices = torch.tensor([id_to_index[patient] for patient in ids])
        comparison = reference[indices] if reference is not None else None
        if shared_only:
            views = stage1._by_plane(slices.to(device), counts, stage1.shared_encoders)
            shared = stage1.shared_fusion(torch.cat(tuple(views.values()), dim=1))
            yield shared, None, stage1.shared_classifier(shared), comparison, labels, indices
            continue
        output = stage1(slices.to(device), counts)
        specific = torch.stack([output["specific"][plane] for plane in PLANES], dim=1)
        yield (output["global_shared"], specific, output["base_logits"],
               comparison, labels, indices)


def run_epoch(model, loader, patients, device, config, split, epoch, output_dir,
              optimizer=None, stage1=None, reference=None):
    training = optimizer is not None
    shared_only = model is None
    if not shared_only:
        model.train(training)
    totals, pairs, satisfied, count = {}, 0, 0, 0
    outputs, gate_batches = [], []
    with torch.set_grad_enabled(training):
        batches = online_features(stage1, loader, device, patients, reference, shared_only) if stage1 is not None else loader
        for shared, specific, base, stage1_final, labels, indices in batches:
            base, labels = base.to(device), labels.to(device)
            if shared_only:
                logits = base
                classification = F.binary_cross_entropy_with_logits(logits, labels)
                raw = {"classification": classification}
                loss = classification * config["lambda_cls"]
                weighted = {"classification": loss}
                batch_pairs = batch_satisfied = 0
            else:
                result = model(shared.to(device), specific.to(device), base)
                logits = result["logits"]
                loss, raw, weighted, pair_count, satisfied_count = stage2_losses(model, result, labels, config)
                batch_pairs, batch_satisfied = pair_count.item(), satisfied_count.item()
                gate_batches.append(result["gates"].detach().cpu())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite stage-2 loss in epoch {epoch}, {split}")
            if training and loss.requires_grad:
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            batch_metrics = {"loss/total": loss.item()}
            for kind, items in (("raw", raw), ("weighted", weighted)):
                batch_metrics.update({f"loss/{kind}/{key}": val.item() for key, val in items.items()})
            for key, value in batch_metrics.items():
                totals[key] = totals.get(key, 0.0) + value * (batch_pairs if key.endswith("/ranking") else len(labels))
            count += len(labels)
            pairs += batch_pairs
            satisfied += batch_satisfied
            outputs.append((indices, labels.cpu(), base.detach().sigmoid().cpu(), stage1_final.sigmoid(),
                            logits.detach().sigmoid().cpu()))
    metrics = {key: value / max(1, pairs if key.endswith("/ranking") else count)
               for key, value in totals.items()}
    # Preserve the exam-weighted training objective alongside the pair-weighted ranking mean.
    if not shared_only:
        metrics["ranking/pairs"] = pairs
        metrics["ranking/satisfaction"] = satisfied / pairs if pairs else None
    indices, y, base, previous, final = [torch.cat(column) for column in zip(*outputs)]
    print(f"Epoch [{epoch}/{config['epochs']}] | {split.title()}", flush=True)
    print("  Epoch losses")
    for key in totals:
        print(f"    {key:32} {metrics[key]:.6g}")
    aucs = {key: auc_by_label(y.numpy(), scores.numpy())
            for key, scores in (("shared", base), ("stage1_final", previous), ("final", final))}
    print(f'{"Disease":16} {"Shared AUC":>10} {"Stage1 AUC":>10} {"Final AUC":>10} {"Delta AUC":>10} {"vs Stage1":>10}')
    for name, auc in aucs["final"].items():
        shared, previous = aucs["shared"][name], aucs["stage1_final"][name]
        delta = None if auc is None else auc - shared
        improvement = None if auc is None else auc - previous
        print(f"{name:16} " + " ".join(f"{format_score(v, signed=i >= 3):>10}"
                                       for i, v in enumerate((shared, previous, auc, delta, improvement))))
        for key, value in zip(("shared", "stage1_final", "final", "delta", "vs_stage1"),
                              (shared, previous, auc, delta, improvement)):
            metrics[f"auc/{key}/{name}"] = value
    if not shared_only:
        gates = torch.cat(gate_batches)
        for i, name in enumerate(DISEASES):
            positive = y[:, i].bool()
            for j, plane in enumerate(PLANES):
                metrics[f"gate/all/{name}/{plane}"] = gates[:, i, j].mean().item()
                metrics[f"gate/positive/{name}/{plane}"] = (gates[positive, i, j].mean().item()
                                                            if positive.any() else None)
        np.savez_compressed(output_dir / f"{split}_{epoch:03d}_gates.npz",
                            patient_ids=patients[indices.numpy()], weights=gates.numpy(),
                            classes=DISEASES, planes=PLANES)
    return metrics


@torch.no_grad()
def prototype_metrics(model, output_dir, epoch):
    mu = model.mean_encoder(model.class_ids)
    sigma = F.softplus(model.std_encoder(model.class_ids)) + model.eps
    unit = F.normalize(mu, dim=-1, eps=model.eps)
    cosine = unit @ unit.T
    alignment = unit @ F.normalize(model.anchors, dim=-1, eps=model.eps).T
    off_diagonal = ~torch.eye(len(mu), dtype=torch.bool, device=mu.device)
    max_cosine = cosine[off_diagonal].max().item() if off_diagonal.any() else None
    metrics = {"prototype/max_off_diagonal_cosine": max_cosine,
               "prototype/near_identical_pair": None if max_cosine is None else int(max_cosine >= 0.99),
               "prototype/near_zero_means": (mu.norm(dim=-1) <= model.eps).sum().item()}
    for i, name in enumerate(DISEASES):
        metrics[f"prototype/mean_norm/{name}"] = mu[i].norm().item()
        metrics[f"prototype/sigma_mean/{name}"] = sigma[i].mean().item()
        metrics[f"prototype/sigma_min/{name}"] = sigma[i].min().item()
        metrics[f"prototype/valid_anchor/{name}"] = int(model.anchors[i].norm().item() > model.eps)
    np.savez_compressed(output_dir / f"prototypes_{epoch:03d}.npz", classes=DISEASES,
                        mu=mu.cpu().numpy(), sigma=sigma.cpu().numpy(), cosine=cosine.cpu().numpy(),
                        anchor_cosine=alignment.cpu().numpy())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("imagenet", "frozen", "finetune", "finetune_softmax", "shared_only", *DIRECT_EXPERIMENTS))
    parser.add_argument("--gate-mode", choices=("dot", "cosine", "ones"),
                        help="View weighting for the two direct-classification experiments")
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--size", type=int, default=256, help="ImageNet experiment input size")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate", type=Path, help="Evaluate a Stage 2 checkpoint on the workbook test split")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = read_config(args.config, parser)
    torch.manual_seed(config["seed"])
    device = torch.device(args.device)
    saved = torch.load(args.evaluate, map_location="cpu", weights_only=True) if args.evaluate else None
    experiment = args.experiment or (saved.get("experiment", "frozen") if saved else ("frozen" if config["freeze_stage1"] else "finetune"))
    if saved and experiment != saved.get("experiment", "frozen"):
        parser.error("experiment does not match the saved Stage 2 model")
    direct = experiment in DIRECT_EXPERIMENTS
    shared_only = experiment == "shared_only"
    if args.gate_mode and not direct:
        parser.error("--gate-mode applies to specific_only and shared_concat")
    default_gate = "cosine" if direct else "dot"
    if experiment == "finetune_softmax":
        default_gate = "sigmoid_softmax"
    gate_mode = saved.get("gate_mode", default_gate) if saved else (args.gate_mode or default_gate)
    if saved and args.gate_mode and args.gate_mode != gate_mode:
        parser.error("--gate-mode must match the saved checkpoint")
    if experiment != "imagenet" and not args.stage1_checkpoint:
        parser.error("this experiment requires --stage1-checkpoint")
    if args.size < 1:
        parser.error("--size must be positive")
    fingerprint = None
    if args.stage1_checkpoint:
        digest = hashlib.sha256()
        with args.stage1_checkpoint.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        fingerprint = digest.hexdigest()
    if saved and saved["stage1_sha256"] != fingerprint:
        parser.error("evaluation requires the same reference Stage 1 checkpoint")
    if saved:
        config = {**saved["config"], **{key: config[key] for key in ("workers", "feature_batch_size", "batch_size")}}
    config["freeze_stage1"] = experiment == "frozen"
    if shared_only:
        config.update(lambda_anchor=0.0, lambda_rank=0.0)
    stage1 = Stage1Model(pretrained=experiment == "imagenet" and not saved)
    size = saved.get("size", args.size) if saved else args.size
    if args.stage1_checkpoint:
        checkpoint = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
        size = checkpoint["size"]
        if experiment != "imagenet":
            stage1.load_state_dict(checkpoint["model"])
        del checkpoint
    if experiment == "imagenet" and not saved:
        for module in (stage1.shared_classifier, stage1.complement):
            for parameter in module.parameters():
                torch.nn.init.zeros_(parameter)
    if saved and "backbone" in saved:
        stage1.load_state_dict(saved["backbone"])
    stage1.requires_grad_(False).eval().to(device)
    metadata = args.metadata or args.data_root / "MRNet_Multilabel_Metadata.xlsx"
    records = read_records(metadata)
    if args.evaluate:
        val_records = [row for row in records if row["Division"] == "test"]
        if not val_records or len({row["Patient ID"] for row in val_records}) != len(val_records):
            parser.error("evaluation requires a nonempty test split with unique patients")
    else:
        train_records, val_records = split_records(records)
        print("Extracting frozen training features", flush=True)
        train_set, train_ids = cache_split(stage1, train_records, args.data_root, size, config, device)
    print("Extracting frozen evaluation features", flush=True)
    val_set, val_ids = cache_split(stage1, val_records, args.data_root, size, config, device)
    reference = val_set.tensors[3]
    if args.stage1_checkpoint and (experiment == "imagenet" or (experiment != "frozen" and saved)):
        baseline = Stage1Model(pretrained=False)
        checkpoint = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
        baseline.load_state_dict(checkpoint["model"])
        del checkpoint
        baseline.requires_grad_(False).eval().to(device)
        reference = cache_split(baseline, val_records, args.data_root, size, config, device)[0].tensors[3]
        if experiment == "imagenet" and not saved:
            train_reference = cache_split(baseline, train_records, args.data_root, size,
                                          config, device)[0].tensors[3]
            train_set = TensorDataset(*train_set.tensors[:3], train_reference, *train_set.tensors[4:])
        del baseline
    if experiment == "imagenet" and not args.stage1_checkpoint:
        reference = torch.zeros_like(reference)
        print("Stage1 AUC column shows the zero-logit baseline for this experiment.", flush=True)
    val_set = TensorDataset(*val_set.tensors[:3], reference, *val_set.tensors[4:])
    tuning = not config["freeze_stage1"] and saved is None
    if tuning:
        stage1.requires_grad_(True)
        stage1.complement.requires_grad_(False)
        if direct:
            stage1.shared_classifier.requires_grad_(False)
        if shared_only:
            stage1.specific_encoders.requires_grad_(False)
    torch.manual_seed(config["seed"])
    shared, specific, base = val_set.tensors[:3]
    model = None
    if not shared_only:
        model = Stage2Model(base.shape[-1], shared.shape[-1], specific.shape[-1],
                            config["prototype_samples"], config["eps"],
                            classification=experiment if direct else "residual", gate_mode=gate_mode).to(device)
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])
    if saved:
        if model is not None:
            model.load_state_dict(saved["model"])
    else:
        if model is not None:
            fit_anchors(model, train_set.tensors[0], train_set.tensors[4], config["ridge_gamma"])
        train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True)
        groups = [] if shared_only else [{"params": [p for p in model.parameters() if p.requires_grad]}]
        if tuning:
            raw = MRNetDataset(train_records, args.data_root, size)
            raw_val = MRNetDataset(val_records, args.data_root, size)
            live_val = DataLoader(raw_val, batch_size=config["feature_batch_size"],
                                  num_workers=config["workers"], collate_fn=collate_packed_views)
            train_loader = DataLoader(raw, batch_size=config["feature_batch_size"], shuffle=True,
                                      num_workers=config["workers"], collate_fn=collate_packed_views)
            groups.append({"params": [p for p in stage1.parameters() if p.requires_grad],
                           "lr": config["backbone_learning_rate"]})
        optimizer = torch.optim.Adam(groups, lr=config["learning_rate"])
        optimizer.zero_grad(set_to_none=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    args.output.mkdir(parents=True, exist_ok=True)
    best = float("-inf")
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as file, SummaryWriter(
        str(args.output / "tensorboard")
    ) as tb:
        writer = csv.writer(file)
        writer.writerow(["epoch", "split", "metric", "value"])
        epochs = [saved["epoch"]] if saved else range(1, config["epochs"] + 1)
        for epoch in epochs:
            if not saved:
                train = run_epoch(model, train_loader, train_ids, device, config, "train", epoch, args.output, optimizer, stage1 if tuning else None, train_set.tensors[3])
                write_metrics(writer, tb, train, "train", epoch)
            split = "test" if saved else "validation"
            if tuning:
                val = run_epoch(model, live_val, val_ids, device, config, split, epoch,
                                args.output, stage1=stage1, reference=reference)
            else:
                val = run_epoch(model, val_loader, val_ids, device, config, split, epoch, args.output)
            write_metrics(writer, tb, val, split, epoch)
            if model is not None:
                write_metrics(writer, tb, prototype_metrics(model, args.output, epoch), "prototype", epoch)
            file.flush()
            tb.flush()
            if not saved:
                scheduler.step()
                state = dict(model={} if shared_only else model.state_dict(), stage1_sha256=fingerprint, epoch=epoch,
                             config=config, validation=val, planes=PLANES, classes=DISEASES,
                             optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                             experiment=experiment, size=size, gate_mode=gate_mode)
                if experiment != "frozen":
                    state["backbone"] = stage1.state_dict()
                torch.save(state, args.output / "last.pt")
                score = val["auc/final/Mean AUC"]
                if score is not None and score > best:
                    best = score
                    torch.save(state, args.output / "best.pt")


if __name__ == "__main__":
    main()
