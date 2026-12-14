"""Independent E5-no-mask-CA experiment with fixed class-balanced BCE."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import shutil

from PIL import Image as _pillow_image
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
import yaml

from data.mrnet_multilabel import DEFAULT_DATA_ROOT, read_records, split_records
from stage2 import fit_anchors
from stage2_contribution_ca import IntraViewContributionStage2
from train_stage1 import DISEASES, write_metrics
from train_stage2 import PLANES, DisentangleAdapter, cache_split
from train_stage2_contribution import image_batches, run_epoch, settings

ROOT = Path(__file__).resolve().parent
LOSS_MODES = ("bce", "pos_weight_bce", "balanced_bce")
SELECTION_METRIC = "auc/final/Mean AUC"
ACL = DISEASES.index("ACL Tear")
MENISCUS = DISEASES.index("Meniscus Tear")


def label_statistics(records, mode):
    labels = torch.tensor([row["target"] for row in records], dtype=torch.float64)
    positive = labels.sum(dim=0)
    negative = len(labels) - positive
    if mode != "bce" and ((positive == 0) | (negative == 0)).any():
        missing = [disease for disease, pos, neg in zip(DISEASES, positive, negative)
                   if pos == 0 or neg == 0]
        raise ValueError(f"Cannot calculate inverse-frequency weights for single-class labels: {missing}")
    w_pos = torch.ones_like(positive)
    w_neg = torch.ones_like(negative)
    if mode == "pos_weight_bce":
        w_pos = negative / positive
    elif mode == "balanced_bce":
        w_pos = len(labels) / (2 * positive)
        w_neg = len(labels) / (2 * negative)
    return {disease: dict(positive=int(pos), negative=int(neg), w_positive=float(wp), w_negative=float(wn))
            for disease, pos, neg, wp, wn in zip(DISEASES, positive, negative, w_pos, w_neg)}


class WeightedCA(IntraViewContributionStage2):
    def __init__(self, dim, config, statistics, *, meniscus_alpha=1.0, meniscus_hard_negative=1.0,
                 online_hard_examples=None):
        super().__init__(len(DISEASES), dim, config)
        self.meniscus_alpha = meniscus_alpha
        self.meniscus_hard_negative = meniscus_hard_negative
        self.online_hard_examples = online_hard_examples
        self.register_buffer("positive_weights", torch.tensor([statistics[d]["w_positive"] for d in DISEASES]))
        self.register_buffer("negative_weights", torch.tensor([statistics[d]["w_negative"] for d in DISEASES]))

    def forward(self, shared, specific, base):
        result = super().forward(shared, specific, base)
        if self.meniscus_alpha != 1.0:
            logits = result["logits"].clone()
            shared_men = result["shared_only"][:, MENISCUS]
            logits[:, MENISCUS] = shared_men + self.meniscus_alpha * (logits[:, MENISCUS] - shared_men)
            result["logits"] = logits
        return result

    @torch.no_grad()
    def online_multipliers(self, logits, labels, epoch):
        cfg = self.online_hard_examples
        progress = min(1.0, max(0.0, (epoch - cfg["warmup"]) / cfg["ramp"]))
        wrong_probability = torch.where(labels == 1, -logits.float(), logits.float()).sigmoid()
        return 1 + cfg["strength"] * progress * wrong_probability.pow(cfg["gamma"])

    def classification_loss(self, logits, labels, *, hard_negative=False, multipliers=None):
        per_element = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        weights = torch.where(labels == 1, self.positive_weights, self.negative_weights)
        if hard_negative and self.meniscus_hard_negative != 1.0:
            selected = (labels[:, ACL] == 1) & (labels[:, MENISCUS] == 0)
            weights[selected, MENISCUS] *= self.meniscus_hard_negative
        if multipliers is not None:
            weights = weights * multipliers
        return (weights * per_element).mean()

    def training_objective(self, shared, base, labels, result, epoch):
        _, raw, weighted, extras = super().training_objective(shared, base, labels, result, epoch)
        if self.config["lambda_cls"]:
            multipliers = None
            if self.training and self.online_hard_examples is not None:
                multipliers = self.online_multipliers(result["logits"], labels, epoch)
                extras["online_hard_multipliers"] = multipliers
            raw["classification"] = self.classification_loss(
                result["logits"], labels, hard_negative=True, multipliers=multipliers)
            weighted["classification"] = self.config["lambda_cls"] * raw["classification"]
        return sum(weighted.values()), raw, weighted, extras


def checkpoint_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "stage2_contribution_ca_weighted.yaml")
    parser.add_argument("--stage2-config", type=Path, help="Override CA Stage 2 hyperparameters for a fresh run")
    parser.add_argument("--classification-loss", choices=LOSS_MODES)
    parser.add_argument("--online-hard-examples", action="store_true",
                        help="Enable all-label online BCE reweighting for a fresh run")
    parser.add_argument("--online-hard-strength", type=float, default=0.5)
    parser.add_argument("--online-hard-gamma", type=float, default=2.0)
    parser.add_argument("--online-hard-warmup", type=int, default=10)
    parser.add_argument("--online-hard-ramp", type=int, default=10)
    parser.add_argument("--meniscus-alpha", type=float, default=1.0,
                        help="Evaluation-only scaling of the Meniscus specific contribution, in [0, 1]")
    parser.add_argument("--meniscus-hard-negative", type=float,
                        help="Training-only Meniscus BCE multiplier for ACL-positive, Meniscus-negative cases")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--resume", type=Path, help="Continue training from last.pt in a new output directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    hard_policy = None
    if args.online_hard_examples:
        if args.evaluate or args.resume:
            parser.error("use --online-hard-examples for fresh training; resume restores it from the checkpoint")
        if (not math.isfinite(args.online_hard_strength) or args.online_hard_strength <= 0
                or not math.isfinite(args.online_hard_gamma) or args.online_hard_gamma <= 0
                or args.online_hard_warmup < 0 or args.online_hard_ramp < 1):
            parser.error("online strength, gamma and ramp must be positive; warmup must be nonnegative")
        if args.meniscus_hard_negative not in (None, 1.0):
            parser.error("run online all-label weighting separately from the Meniscus-only experiment")
        hard_policy = dict(strength=args.online_hard_strength, gamma=args.online_hard_gamma,
                           warmup=args.online_hard_warmup, ramp=args.online_hard_ramp)
    if not 0 <= args.meniscus_alpha <= 1 or (args.meniscus_alpha != 1 and not args.evaluate):
        parser.error("--meniscus-alpha must be in [0, 1] and can only be changed with --evaluate")
    if args.meniscus_hard_negative is not None and (
        args.evaluate or not math.isfinite(args.meniscus_hard_negative) or args.meniscus_hard_negative < 1
    ):
        parser.error("--meniscus-hard-negative must be finite and >= 1 and is for training only")
    if args.stage2_config and (args.resume or args.evaluate):
        parser.error("--stage2-config is for fresh runs; resume and evaluation use the checkpoint config")
    loss_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(loss_config, dict) or set(loss_config) != {"classification_loss"}:
        parser.error("the weighted configuration must define classification_loss")
    loss_mode = args.classification_loss or loss_config["classification_loss"]
    if loss_mode not in LOSS_MODES:
        parser.error("unknown classification_loss")
    config = settings(args.stage2_config, parser, ROOT / "stage2_contribution_e5_no_mask_ca.yaml")
    config["prediction_mode"] = "shared_concat"
    train, test = split_records(read_records(args.metadata or args.data_root / "MRNet_Multilabel_Metadata.xlsx"))
    fingerprint = checkpoint_digest(args.stage1_checkpoint)
    source = args.resume or args.evaluate
    saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True) if source else None
    if saved is None:
        stats = label_statistics(train, loss_mode)
        hard_negative = args.meniscus_hard_negative or 1.0
    else:
        if (saved.get("variant") != "E5-no-mask-CA-weighted" or saved["stage1_sha256"] != fingerprint
                or tuple(saved["classes"]) != DISEASES):
            parser.error("use a weighted CA checkpoint and its original Stage 1")
        if args.classification_loss and args.classification_loss != saved["classification_loss"]:
            parser.error("classification loss must match the saved checkpoint")
        config, stats, loss_mode = saved["config"], saved["label_statistics"], saved["classification_loss"]
        hard_negative = saved.get("meniscus_hard_negative", 1.0)
        hard_policy = saved.get("online_hard_examples")
        if args.meniscus_hard_negative is not None and args.meniscus_hard_negative != hard_negative:
            parser.error("resume requires the checkpoint's Meniscus hard-negative multiplier")
    start_epoch = saved["epoch"] + 1 if args.resume else 1
    if args.resume:
        if not {"optimizer", "scheduler"}.issubset(saved):
            parser.error("--resume requires an optimizer and scheduler checkpoint")
        if start_epoch > config["epochs"]:
            parser.error("the checkpoint already reached its configured total epochs")
        if label_statistics(train, loss_mode) != stats:
            parser.error("training label statistics differ from the checkpoint")
    print(f"classification_loss={loss_mode}", flush=True)
    if hard_policy is not None:
        print(f"online_hard_examples={hard_policy}", flush=True)
    count = sum(row["target"][ACL] == 1 and row["target"][MENISCUS] == 0 for row in train)
    print(f"meniscus_alpha={args.meniscus_alpha:g}, meniscus_hard_negative={hard_negative:g}, train_hard_negatives={count}",
          flush=True)
    for disease, values in stats.items():
        print(f"{disease}: N+={values['positive']} N-={values['negative']} "
              f"w+={values['w_positive']:.6f} w-={values['w_negative']:.6f}", flush=True)

    torch.manual_seed(config["seed"])
    device = torch.device(args.device)
    reference = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
    if (reference["config"].get("shared_mode") != "global"
            or reference["config"].get("teacher_model") != "resnet18"):
        parser.error("use the label-free Global-ResNet Stage 1 checkpoint")
    size = reference["size"]
    backbone = DisentangleAdapter(reference, load_weights=saved is None).eval().requires_grad_(False).to(device)
    del reference
    model = WeightedCA(512, config, stats, meniscus_alpha=args.meniscus_alpha,
                       meniscus_hard_negative=hard_negative, online_hard_examples=hard_policy).to(device)
    args.output.mkdir(parents=True, exist_ok=False)
    test_batches = image_batches(test, args.data_root, size, config)
    if saved is None:
        cached_train, _ = cache_split(backbone, train, args.data_root, size, config, device)
        fit_anchors(model, cached_train.tensors[0], cached_train.tensors[4], config["ridge_gamma"])
        del cached_train
    else:
        backbone.load_state_dict(saved["backbone"])
        model.load_state_dict(saved["model"])
        model.contribution_ema.copy_(saved["contribution_ema"])
    if not args.evaluate:
        for module in (backbone.shared_encoders, backbone.specific_encoders, backbone.fusions):
            module.requires_grad_(True)
        train_batches = image_batches(train, args.data_root, size, config, shuffle=True)
        optimizer = torch.optim.Adam([
            {"params": model.parameters()},
            {"params": [p for p in backbone.parameters() if p.requires_grad],
             "lr": config["backbone_learning_rate"]},
        ], lr=config["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
        if args.resume:
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            print(f"Resuming epoch {start_epoch}/{config['epochs']}", flush=True)
    metadata = dict(variant="E5-no-mask-CA-weighted", classification_loss=loss_mode,
                    online_hard_examples=hard_policy,
                    meniscus_hard_negative=hard_negative,
                    label_statistics=stats, stage1_sha256=fingerprint, classes=DISEASES, planes=PLANES,
                    fusion="shared_concat", gate_mode=model.architecture,
                    best_selection_metric=SELECTION_METRIC)
    (args.output / "run_config.yaml").write_text(yaml.safe_dump(
        dict(config, classification_loss=loss_mode, label_statistics=stats, input_size=size,
             online_hard_examples=hard_policy,
             meniscus_alpha=args.meniscus_alpha, meniscus_hard_negative=hard_negative,
             meniscus_train_hard_negatives=count)), encoding="utf-8")
    best = -float("inf")
    if args.resume:
        best_source = args.resume
        score = saved.get("validation", {}).get(SELECTION_METRIC)
        if score is not None:
            best = score
        previous_best = args.resume.with_name("best.pt")
        if previous_best.is_file() and previous_best != args.resume:
            candidate = torch.load(previous_best, map_location="cpu", weights_only=True, mmap=True)
            compatible = (all(candidate.get(key) == saved.get(key) for key in
                              ("variant", "stage1_sha256", "classes", "classification_loss", "label_statistics"))
                          and candidate.get("meniscus_hard_negative", 1.0) == hard_negative
                          and candidate.get("online_hard_examples") == hard_policy
                          and candidate["epoch"] <= saved["epoch"])
            score = candidate.get("validation", {}).get(SELECTION_METRIC)
            if compatible and score is not None and score >= best:
                best, best_source = score, previous_best
            del candidate
        if best > -float("inf"):
            try:
                os.link(best_source, args.output / "best.pt")
            except OSError:
                shutil.copyfile(best_source, args.output / "best.pt")
        del saved
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as file, SummaryWriter(
        str(args.output / "tensorboard")
    ) as tb:
        writer = csv.writer(file)
        writer.writerow(("epoch", "split", "metric", "value"))
        epochs = [saved["epoch"]] if args.evaluate else range(start_epoch, config["epochs"] + 1)
        for epoch in epochs:
            if not args.evaluate:
                train_metrics = run_epoch(model, backbone, train_batches, device, True, None, DISEASES,
                                          args.output, "train", epoch, optimizer)
                write_metrics(writer, tb, train_metrics, "train", epoch)
            test_metrics = run_epoch(model, backbone, test_batches, device, True, None, DISEASES,
                                     args.output, "test", epoch)
            with torch.no_grad(), np.load(args.output / f"test_{epoch:03d}_attention.npz") as predictions:
                logits = torch.from_numpy(predictions["logits"]).to(device)
                labels = torch.from_numpy(predictions["labels"]).to(device)
                test_metrics["loss/configured_classification"] = model.classification_loss(logits, labels).item()
                for acl in (0, 1):
                    group = predictions["labels"][:, ACL] == acl
                    target = predictions["labels"][group, MENISCUS]
                    score = (float(roc_auc_score(target, predictions["logits"][group, MENISCUS]))
                             if np.unique(target).size == 2 else None)
                    test_metrics[f"auc/final/Meniscus Tear/ACL={acl}"] = score
                    print(f"Epoch {epoch} | test | Meniscus AUC (ACL={acl}): "
                          f"{score if score is not None else 'N/A'}", flush=True)
            print(f"Epoch {epoch} | test | {loss_mode}={test_metrics['loss/configured_classification']:.5f}",
                  flush=True)
            write_metrics(writer, tb, test_metrics, "test", epoch)
            file.flush()
            tb.flush()
            if not args.evaluate:
                scheduler.step()
                state = dict(metadata, config=config, epoch=epoch, size=size,
                             model=model.state_dict(), backbone=backbone.state_dict(),
                             contribution_ema=model.contribution_ema.cpu(), validation=test_metrics,
                             optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
                temporary = args.output / "checkpoint.tmp"
                torch.save(state, temporary)
                temporary.replace(args.output / "last.pt")
                score = test_metrics[SELECTION_METRIC]
                if score is not None and score > best:
                    best = score
                    try:
                        os.link(args.output / "last.pt", temporary)
                    except OSError:
                        shutil.copyfile(args.output / "last.pt", temporary)
                    temporary.replace(args.output / "best.pt")
                    print(f"Saved best.pt at epoch {epoch} | test Final Mean AUC={score:.5f}", flush=True)


if __name__ == "__main__":
    main()
