"""Fine-tune SKM-TEA shared_concat and evaluate on the workbook test split."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil

from PIL import Image as _pillow_image
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.mrnet_multilabel import MRNetDataset
from data.packed_views import collate_packed_views
from data.skm_tea import DEFAULT_ROOT, METADATA_FILENAME, read_skm_tea
from skm_tea_model import SKMTEABackbone, SKMTEASharedConcat
from stage2 import fit_anchors, stage2_losses
from train_stage1 import write_metrics
from train_stage2 import PLANES, cache_split, read_config

SELECTION_METRIC = "auc/final/Mean AUC"


def run_epoch(model, backbone, batches, diseases, config, device, output, epoch, split, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sums = {}
    count = pairs = satisfied = 0
    predictions, targets, gates, patients = [], [], [], []
    with torch.set_grad_enabled(training):
        for slices, counts, labels, ids in batches:
            labels = labels.to(device)
            features = backbone(slices.to(device), counts)
            specific = torch.stack([features["specific"][plane] for plane in PLANES], dim=1)
            result = model(features["global_shared"], specific, features["base_logits"])
            loss, raw, weighted, batch_pairs, batch_satisfied = stage2_losses(model, result, labels, config)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {split} loss at epoch {epoch}")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            batch_size, batch_pairs = len(ids), batch_pairs.item()
            values = {"loss/total": loss.item()}
            for kind, items in (("raw", raw), ("weighted", weighted)):
                values.update({f"loss/{kind}/{name}": value.item() for name, value in items.items()})
            for key, value in values.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + value * (batch_pairs if key.endswith("/ranking") else batch_size)
            count += batch_size
            pairs += batch_pairs
            satisfied += batch_satisfied.item()
            predictions.append(result["logits"].detach().float().cpu())
            targets.append(labels.cpu())
            gates.append(result["gates"].detach().cpu())
            patients.extend(ids)
    metrics = {key: value / max(1, pairs if key.endswith("/ranking") else count)
               for key, value in loss_sums.items()}
    metrics["ranking/pairs"] = pairs
    metrics["ranking/satisfaction"] = satisfied / pairs if pairs else None
    scores, labels = torch.cat(predictions).numpy(), torch.cat(targets).numpy()
    weights = torch.cat(gates).numpy()
    aucs = []
    for index, disease in enumerate(diseases):
        positive = labels[:, index] == 1
        auc = float(roc_auc_score(labels[:, index], scores[:, index])) if positive.any() and not positive.all() else None
        aucs.append(auc)
        metrics[f"auc/final/{disease}"] = auc
        for view, plane in enumerate(PLANES):
            metrics[f"gate/all/{disease}/{plane}"] = weights[:, index, view].mean().item()
            metrics[f"gate/positive/{disease}/{plane}"] = (
                weights[positive, index, view].mean().item() if positive.any() else None)
    valid = [auc for auc in aucs if auc is not None]
    metrics["auc/final/Mean AUC"] = sum(valid) / len(valid) if valid else None
    np.savez_compressed(output / f"{split}_{epoch:03d}_gates.npz", patient_ids=patients,
                        weights=weights, classes=diseases, planes=PLANES)
    print(f"Epoch {epoch} | {split} | loss {metrics['loss/total']:.5f}", flush=True)
    for disease, auc in zip((*diseases, "Mean AUC"), (*aucs, metrics["auc/final/Mean AUC"])):
        print(f"  {disease}: {'N/A' if auc is None else format(auc, '.5f')}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("shared_concat",), default="shared_concat")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--resume", type=Path, help="Resume Stage 2 from last.pt in a new output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = read_config(args.config, parser)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    train, test, diseases = read_skm_tea(args.metadata or args.data_root / METADATA_FILENAME)
    digest = hashlib.sha256()
    with args.stage1_checkpoint.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    fingerprint = digest.hexdigest()
    checkpoint = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
    source = args.resume or args.evaluate
    saved = torch.load(source, map_location="cpu", weights_only=True) if source else None
    start_epoch = 1
    if saved is not None:
        if (tuple(saved["classes"]) != diseases or saved["stage1_sha256"] != fingerprint
                or saved["experiment"] != args.experiment):
            parser.error("the checkpoint requires the original Stage 1 checkpoint, label order and experiment")
        config = saved["config"]
    if args.resume:
        if not {"optimizer", "scheduler"}.issubset(saved):
            parser.error("resume requires a training checkpoint with optimizer and scheduler state")
        start_epoch = saved["epoch"] + 1
        if start_epoch > config["epochs"]:
            parser.error("the checkpoint has already reached the configured total epochs")
    if args.batch_size is not None:
        config["feature_batch_size"] = args.batch_size
    config["freeze_stage1"] = False
    torch.manual_seed(config["seed"])
    device = torch.device(args.device)
    size = checkpoint["size"]
    backbone = SKMTEABackbone(checkpoint, len(diseases)).eval().requires_grad_(False).to(device)
    args.output.mkdir(parents=True, exist_ok=False)
    if saved is None:
        cached, _ = cache_split(backbone, train, args.data_root, size, config, device)
        torch.manual_seed(config["seed"])
    model = SKMTEASharedConcat(len(diseases), config).to(device)
    if saved is None:
        fit_anchors(model, cached.tensors[0], cached.tensors[4], config["ridge_gamma"])
        del cached
    else:
        backbone.load_state_dict(saved["backbone"])
        model.load_state_dict(saved["model"])
    if not args.evaluate:
        for module in (backbone.shared_encoders, backbone.specific_encoders, backbone.fusions):
            module.requires_grad_(True)
        optimizer = torch.optim.Adam([
            {"params": model.parameters()},
            {"params": [p for p in backbone.parameters() if p.requires_grad],
             "lr": config["backbone_learning_rate"]},
        ], lr=config["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
        if args.resume:
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            print(f"Resuming Stage 2 at epoch {start_epoch}/{config['epochs']}", flush=True)

    def make_loader(records, shuffle=False):
        return DataLoader(MRNetDataset(records, args.data_root, size),
                         batch_size=config["feature_batch_size"], shuffle=shuffle,
                         num_workers=config["workers"], collate_fn=collate_packed_views)

    test_batches = make_loader(test)
    if not args.evaluate:
        train_batches = make_loader(train, shuffle=True)
    best = -float("inf")
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as file, SummaryWriter(
        str(args.output / "tensorboard")
    ) as tb:
        writer = csv.writer(file)
        writer.writerow(("epoch", "split", "metric", "value"))
        if args.resume:
            previous_best = args.resume.with_name("best.pt")
            candidates = [args.resume]
            if previous_best.is_file() and previous_best != args.resume:
                candidates.append(previous_best)
            for path in candidates:
                candidate = saved if path == args.resume else torch.load(
                    path, map_location="cpu", weights_only=True, mmap=True)
                if (candidate["stage1_sha256"] != fingerprint or candidate["experiment"] != args.experiment
                        or tuple(candidate["classes"]) != diseases or candidate["epoch"] > saved["epoch"]):
                    continue
                backbone.load_state_dict(candidate["backbone"])
                model.load_state_dict(candidate["model"])
                split = "resume_last_test" if path == args.resume else "resume_best_test"
                scores = run_epoch(model, backbone, test_batches, diseases, config, device,
                                   args.output, candidate["epoch"], split)
                write_metrics(writer, tb, scores, split, candidate["epoch"])
                score = scores[SELECTION_METRIC]
                if score is not None and score > best:
                    best = score
                    state = dict(candidate, test=scores, best_selection_metric=SELECTION_METRIC)
                    temporary = args.output / "checkpoint.tmp"
                    torch.save(state, temporary)
                    temporary.replace(args.output / "best.pt")
                    del state
            del candidate
            backbone.load_state_dict(saved["backbone"])
            model.load_state_dict(saved["model"])
            del saved
        epochs = (saved["epoch"],) if args.evaluate else range(start_epoch, config["epochs"] + 1)
        for epoch in epochs:
            if not args.evaluate:
                metrics = run_epoch(model, backbone, train_batches, diseases, config, device,
                                    args.output, epoch, "train", optimizer)
                write_metrics(writer, tb, metrics, "train", epoch)
            test_metrics = run_epoch(model, backbone, test_batches, diseases, config, device,
                                     args.output, epoch, "test")
            write_metrics(writer, tb, test_metrics, "test", epoch)
            file.flush()
            tb.flush()
            if not args.evaluate:
                scheduler.step()
                state = dict(model=model.state_dict(), backbone=backbone.state_dict(), config=config,
                             epoch=epoch, size=size, classes=diseases, experiment=args.experiment,
                             gate_mode="cosine", stage1_sha256=fingerprint, train=metrics, test=test_metrics,
                             best_selection_metric=SELECTION_METRIC,
                             optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
                temporary = args.output / "checkpoint.tmp"
                torch.save(state, temporary)
                temporary.replace(args.output / "last.pt")
                score = test_metrics[SELECTION_METRIC]
                if score is not None and score > best:
                    best = score
                    shutil.copyfile(args.output / "last.pt", temporary)
                    temporary.replace(args.output / "best.pt")
                    print(f"Saved best.pt at epoch {epoch} | test Final Mean AUC={best:.5f}", flush=True)


if __name__ == "__main__":
    main()
