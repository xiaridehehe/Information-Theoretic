"""Train without disease labels, then evaluate frozen representations."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.mrnet_multilabel import DEFAULT_DATA_ROOT, PLANES, MRNetDataset, read_records, split_records
from data.packed_views import collate_packed_views
from stage1_disentangle import DisentangleModel, ReferenceTeacher, TEACHER_DIMS, disentangle_losses
from train_stage1 import DISEASES, auc_by_label, format_score, write_metrics


def loader(args, records, *, augment=False, foreground=False, batch_size=None):
    dataset = MRNetDataset(records, args.data_root, args.size, augment, foreground_only=foreground)
    return DataLoader(dataset, batch_size=batch_size or args.batch_size, shuffle=augment,
                      num_workers=args.workers, collate_fn=collate_packed_views)


def reference_cache(args, records, teacher_name, device):
    batches = loader(args, records, foreground=True, batch_size=1)
    ids = [row["Patient ID"] for row in records]
    files = []
    for views in batches.dataset.paths:
        for path in views:
            stat = path.stat()
            files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    signature = json.dumps([1, teacher_name, args.size, PLANES, ids, files])
    key = hashlib.sha256(signature.encode()).hexdigest()
    cache_path = args.cache_dir / f"{teacher_name}-{key}.pt"
    if cache_path.is_file():
        print(f"Loading references from {cache_path}", flush=True)
        features = torch.load(cache_path, map_location="cpu", weights_only=True)
    else:
        print(f"Extracting {teacher_name} references for {len(ids)} exams", flush=True)
        teacher = ReferenceTeacher(teacher_name).to(device)
        chunks = []
        for step, (slices, counts, _, _) in enumerate(batches, 1):
            chunks.append(teacher(slices, counts, args.teacher_chunk_size))
            if step % 100 == 0 or step == len(ids):
                print(f"Cached {step}/{len(ids)} reference exams", flush=True)
        features = torch.cat(chunks)
    if features.shape != (len(ids), len(PLANES), TEACHER_DIMS[teacher_name]) or not features.isfinite().all():
        raise ValueError(f"Invalid reference features for {cache_path}")
    if not cache_path.is_file():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_path.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
        try:
            torch.save(features, temp_path)
            temp_path.replace(cache_path)
        finally:
            temp_path.unlink(missing_ok=True)
    return dict(zip(ids, features))


def run_epoch(model, batches, references, device, config, tb, split, epoch, optimizer=None, *, bf16=False):
    training = optimizer is not None
    model.train(training)
    totals = defaultdict(float)
    all_features = defaultdict(list)
    seen = 0
    with torch.set_grad_enabled(training):
        for step, (slices, counts, _, ids) in enumerate(batches):
            target = torch.stack([references[patient] for patient in ids]).to(device)
            reference = dict(zip(PLANES, target.unbind(dim=1)))
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                output = model(slices.to(device), counts)
                total, raw, weighted, prediction, residual = disentangle_losses(output, reference, config)
            if not total.isfinite():
                raise FloatingPointError(f"Nonfinite loss in {split}, epoch {epoch}, batch {step + 1}")
            if training:
                total.backward()
                optimizer.step()
            scalars = {"loss/total": total.item()}
            for scope, values in (("loss/raw", raw), ("loss/weighted", weighted),
                                  ("error/prediction", prediction), ("error/residual", residual)):
                scalars.update({f"{scope}/{key}": value.item() for key, value in values.items()})
            for branch, features in zip(("shared", "specific", "fused"), output[:3]):
                for key, feature in features.items():
                    name = f"feature_variance/{branch}/{key}"
                    feature = feature.detach().float().cpu()
                    all_features[name].append(feature)
                    if len(ids) > 1:
                        tb.add_scalar(f"{split}/batch/{name}", feature.var(0, unbiased=False).mean(),
                                      (epoch - 1) * len(batches) + step)
            for key, value in scalars.items():
                totals[key] += value * len(ids)
                tb.add_scalar(f"{split}/batch/{key}", value, (epoch - 1) * len(batches) + step)
            seen += len(ids)
    metrics = {key: value / seen for key, value in totals.items()}
    metrics.update({key: torch.cat(values).var(0, unbiased=False).mean().item() if seen > 1 else None
                    for key, values in all_features.items()})
    print(f"Epoch {epoch} | {split} | " + " | ".join(
        f"{key}={format_score(value)}" for key, value in metrics.items()), flush=True)
    return metrics


@torch.no_grad()
def probe_features(model, batches, device):
    features, labels = defaultdict(list), []
    for slices, counts, targets, _ in batches:
        _, specific, fused = model.encode(slices.to(device), counts)
        shared = torch.cat(tuple(fused.values()), dim=1).cpu()
        private = torch.cat(tuple(specific.values()), dim=1).cpu()
        for name, values in (("Shared", shared), ("Specific", private),
                             ("Fusion", torch.cat((shared, private), dim=1))):
            features[name].append(values)
        labels.append(targets)
    return {name: torch.cat(values).numpy() for name, values in features.items()}, torch.cat(labels).numpy()


def evaluate_probes(model, args, metadata, device, output):
    model.eval().requires_grad_(False)
    train, test = split_records(read_records(metadata))
    train_x, train_y = probe_features(model, loader(args, train), device)
    test_x, test_y = probe_features(model, loader(args, test), device)
    aucs = {}
    for branch, features in train_x.items():
        scores = np.zeros_like(test_y)
        missing = []
        for index, disease in enumerate(DISEASES):
            target = train_y[:, index]
            if np.unique(target).size < 2:
                missing.append(disease)
                continue
            probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            probe.fit(features, target)
            scores[:, index] = probe.decision_function(test_x[branch])
        aucs[branch] = auc_by_label(test_y, scores)
        for disease in missing:
            aucs[branch][disease] = None
        valid = [aucs[branch][disease] for disease in DISEASES if aucs[branch][disease] is not None]
        aucs[branch]["Mean AUC"] = sum(valid) / len(valid) if valid else None

    headers = ("Disease", "Shared AUC", "Specific AUC", "Fusion AUC", "Delta AUC")
    print("  ".join(f"{header:>14}" for header in headers))
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        for disease in (*DISEASES, "Mean AUC"):
            shared, specific, fusion = (aucs[name][disease] for name in ("Shared", "Specific", "Fusion"))
            delta = fusion - shared if fusion is not None and shared is not None else None
            row = [disease, *(format_score(value) for value in (shared, specific, fusion)),
                   format_score(delta, signed=True)]
            writer.writerow(row)
            print("  ".join(f"{value:>14}" for value in row))


def main(grouped_holdout=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--shared-mode", choices=("global", "pairwise"))
    parser.add_argument("--teacher-model", choices=TEACHER_DIMS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/stage1_reference_cache"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--teacher-chunk-size", type=int, default=32)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true", help="Use CUDA bfloat16 autocast to reduce activation memory")
    parser.add_argument("--resume", type=Path, help="Continue from last.pt in a new output directory")
    probe_options = parser.add_mutually_exclusive_group()
    probe_options.add_argument("--skip-probe", action="store_true", help="Train using metadata without labels")
    probe_options.add_argument("--probe-checkpoint", type=Path, help="Evaluate probes on an existing checkpoint")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--bf16 requires a CUDA device with bfloat16 support")
    if args.resume and args.probe_checkpoint:
        parser.error("--resume and --probe-checkpoint cannot be used together")
    metadata = args.metadata or args.data_root / "MRNet_Multilabel_Metadata.xlsx"
    if args.probe_checkpoint:
        checkpoint = torch.load(args.probe_checkpoint, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        args.size = checkpoint["size"]
        model = DisentangleModel(config["shared_mode"], config["teacher_model"], pretrained=False).to(device)
        model.load_state_dict(checkpoint["model"])
        args.output.mkdir(parents=True, exist_ok=True)
        evaluate_probes(model, args, metadata, device, args.output / "probe_auc.csv")
        return
    config = yaml.safe_load(Path(__file__).with_name("stage1_disentangle.yaml").read_text(encoding="utf-8"))
    if args.config:
        overrides = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict) or overrides.keys() - config.keys():
            parser.error("config must use keys from stage1_disentangle.yaml")
        config.update(overrides)
    for key in ("shared_mode", "teacher_model"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    resumed = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    start_epoch = 1
    if resumed is not None:
        if args.config and config != resumed["config"]:
            parser.error("resume config must match the saved training config")
        for key in ("shared_mode", "teacher_model"):
            if getattr(args, key) is not None and getattr(args, key) != resumed["config"][key]:
                parser.error(f"--{key.replace('_', '-')} must match the checkpoint")
        config = resumed["config"]
        args.size = resumed["size"]
        start_epoch = resumed["epoch"] + 1
        if args.epochs < start_epoch:
            parser.error("--epochs is the total target epoch and must exceed the saved epoch")
        if "total_epochs" in resumed and args.epochs != resumed["total_epochs"]:
            parser.error("--epochs must match the checkpoint's saved scheduler horizon")
    if config["shared_mode"] not in ("global", "pairwise") or config["teacher_model"] not in TEACHER_DIMS:
        parser.error("invalid shared_mode or teacher_model")
    for key, value in config.items():
        if key.startswith(("lambda_", "mi_")) and (type(value) not in (int, float)
                or not math.isfinite(value) or value < 0 or (key.startswith("mi_") and value == 0)):
            parser.error(f"invalid value for {key}")
    if config["mi_eps"] >= 1 or (args.batch_size < 2 and (config["lambda_con"] or config["lambda_red"])):
        parser.error("MI requires mi_eps < 1 and batch-size >= 2 when enabled")
    if (min(args.epochs, args.batch_size, args.teacher_chunk_size, args.size) < 1
            or args.workers < 0 or not 0 < args.validation_fraction < 1
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("invalid training arguments")

    train, _ = split_records(read_records(metadata, include_labels=False))
    minimum = 2 if config["lambda_con"] or config["lambda_red"] else 1
    if len(train) < 2 * minimum:
        parser.error(f"need at least {2 * minimum} training exams for the holdout")
    count = min(len(train) - minimum, max(minimum, round(len(train) * args.validation_fraction)))
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed)).tolist()
    if resumed is not None:
        saved_ids = set(resumed["validation_ids"])
        by_id = {row["Patient ID"]: row for row in train}
        if not saved_ids.issubset(by_id):
            parser.error("resume metadata is missing validation IDs from the checkpoint")
        validation = [by_id[patient] for patient in resumed["validation_ids"]]
        fit = [row for row in train if row["Patient ID"] not in saved_ids]
        if min(len(fit), len(validation)) < minimum:
            parser.error("saved split does not contain enough training and validation exams")
    elif grouped_holdout is None:
        fit = [train[i] for i in order[count:]]
        validation = [train[i] for i in order[:count]]
    else:
        fit, validation = grouped_holdout(train, order, count)
        if min(len(fit), len(validation)) < minimum:
            parser.error("grouped holdout does not have enough exams")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as file:
        references = reference_cache(args, train, config["teacher_model"], device)
        fit_loader = loader(args, fit, augment=True)
        val_loader = loader(args, validation)
        model = DisentangleModel(config["shared_mode"], config["teacher_model"], pretrained=resumed is None).to(device)
        if resumed is not None:
            model.load_state_dict(resumed["model"])
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if resumed is not None and "optimizer" in resumed and "scheduler" in resumed:
            optimizer.load_state_dict(resumed["optimizer"])
            scheduler.load_state_dict(resumed["scheduler"])
        elif resumed is not None:
            lr = args.lr * (1 + math.cos(math.pi * resumed["epoch"] / args.epochs)) / 2
            optimizer.param_groups[0]["lr"] = lr
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - resumed["epoch"])
            print(f"Legacy checkpoint: starting fresh Adam at lr={lr:.8g}", flush=True)
        writer = csv.writer(file)
        writer.writerow(["epoch", "split", "metric", "value"])
        best = float("inf")
        if resumed is not None:
            previous_best = args.resume.with_name("best.pt")
            source = args.resume
            best = resumed["validation"]["loss/total"]
            if previous_best.is_file() and previous_best != args.resume:
                candidate = torch.load(previous_best, map_location="cpu", weights_only=True)
                if (candidate["config"] == config and candidate["size"] == args.size
                        and candidate["validation_ids"] == resumed["validation_ids"]
                        and candidate["epoch"] <= resumed["epoch"]
                        and candidate["validation"]["loss/total"] < best):
                    best = candidate["validation"]["loss/total"]
                    source = previous_best
                del candidate
            shutil.copyfile(source, args.output / "best.pt")
            print(f"Continuing at epoch {start_epoch} through {args.epochs}", flush=True)
            del resumed
        with SummaryWriter(log_dir=str(args.output / "tensorboard")) as tb:
            for epoch in range(start_epoch, args.epochs + 1):
                for split, batches, opt in (("train", fit_loader, optimizer),
                                            ("validation", val_loader, None)):
                    metrics = run_epoch(model, batches, references, device, config, tb, split, epoch, opt,
                                        bf16=args.bf16)
                    write_metrics(writer, tb, metrics, split, epoch)
                file.flush()
                tb.flush()
                scheduler.step()
                state = dict(model=model.state_dict(), config=config, size=args.size, epoch=epoch,
                             validation=metrics, validation_ids=[row["Patient ID"] for row in validation],
                             optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                             total_epochs=args.epochs)
                temporary = args.output / "checkpoint.tmp"
                torch.save(state, temporary)
                temporary.replace(args.output / "last.pt")
                if metrics["loss/total"] < best:
                    best = metrics["loss/total"]
                    shutil.copyfile(args.output / "last.pt", temporary)
                    temporary.replace(args.output / "best.pt")
    if not args.skip_probe:
        checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        print(f"Evaluating frozen probes from epoch {checkpoint['epoch']}", flush=True)
        evaluate_probes(model, args, metadata, device, args.output / "probe_auc.csv")


if __name__ == "__main__":
    main()
