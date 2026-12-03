import argparse
import csv
import math
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image as _pillow_image
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.mrnet_multilabel import DEFAULT_DATA_ROOT, MRNetDataset, read_records, split_records
from data.packed_views import collate_stage1
from stage1 import LOSS_KEYS, Stage1Model, stage1_losses


DISEASES = ("Abnormal", "ACL Tear", "Meniscus Tear")
DEFAULT_CONFIG = Path(__file__).with_name("stage1.yaml")


def auc_by_label(labels, scores):
    aucs = {}
    for i, name in enumerate(DISEASES):
        aucs[name] = (float(roc_auc_score(labels[:, i], scores[:, i]))
                      if labels[:, i].min() != labels[:, i].max() else None)
    valid = [auc for auc in aucs.values() if auc is not None]
    aucs["Mean AUC"] = sum(valid) / len(valid) if valid else None
    return aucs


def format_score(value, signed=False):
    return "N/A" if value is None else format(value, "+.4f" if signed else ".4f")


def print_losses(metrics):
    print(f'  Total Loss: {metrics["loss/total"]:.6g}')
    for name in LOSS_KEYS:
        print(f'  {name.title():13s} {metrics[f"loss/raw/{name}"]:.6g}'
              f' (weighted {metrics[f"loss/weighted/{name}"]:.6g})', flush=True)


def run_epoch(model, loader, device, config, epoch, epochs, optimizer=None):
    training = optimizer is not None
    split = "Train" if training else "Validation"
    model.train(training)
    totals = defaultdict(float)
    features = defaultdict(list)
    labels, base_scores, final_scores = [], [], []
    exam_count = 0
    with torch.set_grad_enabled(training):
        for batch, (slices, counts, target, _, background) in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(slices.to(device), counts, None if background is None else background.to(device))
            total, raw, weighted = stage1_losses(output, target.to(device), config)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite loss in {split}, epoch {epoch}, batch {batch}")
            if training and total.requires_grad:
                total.backward()
                optimizer.step()
            metrics = {"loss/total": total.item()}
            for kind, losses in (("raw", raw), ("weighted", weighted)):
                metrics.update({f"loss/{kind}/{name}": value.item() for name, value in losses.items()})
            for key, value in metrics.items():
                totals[key] += value * len(target)
            exam_count += len(target)
            labels.append(target)
            base_scores.append(output["base_logits"].detach().float().sigmoid().cpu())
            final_scores.append(output["final_logits"].detach().float().sigmoid().cpu())
            for branch in ("shared", "specific", "background"):
                for plane, feature in output.get(branch, {}).items():
                    features[f"{branch}/{plane}"].append(feature.detach().float().cpu())
            features["shared/global"].append(output["global_shared"].detach().float().cpu())

    metrics = {key: value / exam_count for key, value in totals.items()}
    y = torch.cat(labels).numpy()
    shared = auc_by_label(y, torch.cat(base_scores).numpy())
    final = auc_by_label(y, torch.cat(final_scores).numpy())
    print(f"Epoch [{epoch}/{epochs}] | {split}\n\nLoss:")
    print_losses(metrics)
    print(f'\n{"Disease":16} {"Shared AUC":>10} {"Final AUC":>10} {"Delta AUC":>10}')
    for name in shared:
        base_auc, final_auc = shared[name], final[name]
        delta = None if base_auc is None or final_auc is None else final_auc - base_auc
        print(f"{name:16} {format_score(base_auc):>10} {format_score(final_auc):>10}"
              f" {format_score(delta, signed=True):>10}")
        for kind, score in (("shared", base_auc), ("final", final_auc), ("delta", delta)):
            metrics[f"auc/{kind}/{name}"] = score
    print("\nFeature variance across exams (mean over channels):")
    for name, chunks in features.items():
        variance = (torch.cat(chunks).var(dim=0, unbiased=False).mean().item()
                    if exam_count > 1 else None)
        metrics[f"feature_variance/{name}"] = variance
        collapsed = None if variance is None else int(variance <= 1e-8)
        metrics[f"feature_collapse/{name}"] = collapsed
        value = "N/A" if variance is None else f"{variance:.6g}"
        print(f"  {name:20} {value}" + (" (near-constant)" if collapsed else ""))
    return metrics


def write_metrics(csv_writer, tb, metrics, split, epoch):
    scope = f"{split}/epoch"
    for key, value in metrics.items():
        csv_writer.writerow([epoch, split, key, "N/A" if value is None else value])
        if value is None:
            tb.add_text(f"{scope}/{key}", "N/A", epoch)
        else:
            tb.add_scalar(f"{scope}/{key}", value, epoch)


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate MRNet stage 1")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/stage1"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--degrees", type=float, default=10)
    parser.add_argument("--translate", type=float, default=0.05)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-pretrained", action="store_true", help="Use random weights for smoke testing")
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument("--evaluate", type=Path, help="Evaluate a stage-1 checkpoint")
    checkpoint_args.add_argument("--resume", type=Path, help="Continue from a saved epoch into a new output directory")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.size) < 1 or args.workers < 0:
        parser.error("epochs, batch-size and size must be positive and workers nonnegative")
    checkpoint_path = args.evaluate or args.resume
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True) if checkpoint_path else None
    completed = checkpoint["epoch"] if args.resume else 0
    if args.resume:
        if not {"optimizer", "scheduler"} <= checkpoint.keys():
            parser.error("--resume requires Adam and scheduler states")
        if args.epochs != checkpoint["scheduler"]["T_max"] or args.epochs <= completed:
            parser.error("--epochs must match the saved cosine schedule and exceed the completed epoch")
        if any((args.output / name).exists() for name in ("metrics.csv", "last.pt", "best.pt")):
            parser.error("--resume requires a fresh --output directory")
    defaults = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config = checkpoint["config"] if checkpoint else defaults
    if args.config:
        overrides = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict) or overrides.keys() - defaults.keys():
            parser.error("config must be a mapping with stage1.yaml keys")
        config = {**config, **overrides}
    for key, value in config.items():
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            parser.error(f"{key} must be numeric and finite")
        if value < 0 or (key.startswith("mi_") and value == 0):
            parser.error(f"invalid value for {key}: {value}")
    if config["mi_eps"] >= 1:
        parser.error("mi_eps must be less than 1")
    if args.batch_size == 1 and any(config[f"lambda_{k}"] for k in ("con", "red", "pur")):
        parser.error("MI constraints require --batch-size of at least 2")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    size = checkpoint["size"] if checkpoint else args.size
    metadata = args.metadata or args.data_root / "MRNet_Multilabel_Metadata.xlsx"
    train, val = split_records(read_records(metadata))

    def make_loader(records, training):
        dataset = MRNetDataset(records, args.data_root, size, training, args.degrees,
                               args.translate, include_background=bool(config["lambda_pur"]))
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                          num_workers=args.workers, collate_fn=collate_stage1)

    val_loader = make_loader(val, False)
    model = Stage1Model(pretrained=not (checkpoint or args.no_pretrained)).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
    if not args.evaluate:
        train_loader = make_loader(train, True)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        if args.resume:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])

    best = float("-inf")
    prior_best = args.resume.with_name("best.pt") if args.resume else None
    if prior_best and prior_best.is_file():
        previous = torch.load(prior_best, map_location="cpu", weights_only=True)
        score = previous["validation"]["auc/final/Mean AUC"]
        if score is not None:
            best = score
        del previous
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as file, SummaryWriter(
        log_dir=str(args.output / "tensorboard")
    ) as tb:
        writer = csv.writer(file)
        writer.writerow(["epoch", "split", "metric", "value"])

        if prior_best and prior_best.is_file():
            shutil.copy2(prior_best, args.output / "best.pt")
        epochs = checkpoint["epoch"] if args.evaluate else args.epochs
        for epoch in ([epochs] if args.evaluate else range(completed + 1, epochs + 1)):
            if not args.evaluate:
                training = run_epoch(model, train_loader, device, config, epoch, epochs, optimizer)
                write_metrics(writer, tb, training, "train", epoch)
            validation = run_epoch(model, val_loader, device, config, epoch, epochs)
            write_metrics(writer, tb, validation, "validation", epoch)
            file.flush()
            tb.flush()
            if args.evaluate:
                break
            scheduler.step()
            state = dict(model=model.state_dict(), config=config, size=size, epoch=epoch,
                         validation=validation, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict())
            torch.save(state, args.output / "last.pt")
            score = validation["auc/final/Mean AUC"]
            if score is not None and score > best:
                best = score
                torch.save(state, args.output / "best.pt")


if __name__ == "__main__":
    main()
