"""Load a weighted CA checkpoint and report MRNet classification metrics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def classification_metrics(labels, logits, threshold):
    if (labels.ndim != 2 or labels.shape != logits.shape or labels.shape[1] != 3
            or not np.isfinite(logits).all() or not np.isin(labels, [0, 1]).all()):
        raise ValueError("Expected finite MRNet logits and three binary labels per patient")
    if not np.ptp(labels, axis=0).all():
        raise ValueError("Each label needs both positive and negative evaluation examples")
    cutoff = np.log(threshold) - np.log1p(-threshold)
    predictions = logits >= cutoff
    abn, acl, men = roc_auc_score(labels, logits, average=None)
    return {
        "Abn AUC": float(abn),
        "ACL AUC": float(acl),
        "Men AUC": float(men),
        "Macro AUC": float(np.mean([abn, acl, men])),
        "mAP": float(average_precision_score(labels, logits, average="macro")),
        "Macro F1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "Micro F1": float(f1_score(labels, predictions, average="micro", zero_division=0)),
        "Micro AUC": float(roc_auc_score(labels.ravel(), logits.ravel())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", help="Defaults to CUDA when available")
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    evaluator = Path(__file__).with_name("train_stage2_contribution_ca_weighted.py").resolve()
    command = [sys.executable, "-u", str(evaluator), "--evaluate", str(args.checkpoint),
               "--stage1-checkpoint", str(args.stage1_checkpoint), "--data-root", str(args.data_root),
               "--output", str(args.output)]
    if args.metadata:
        command.extend(("--metadata", str(args.metadata)))
    if args.device:
        command.extend(("--device", args.device))
    subprocess.run(command, check=True)
    archive, = args.output.glob("test_*_attention.npz")
    with np.load(archive, allow_pickle=False) as data:
        if tuple(data["classes"]) != ("Abnormal", "ACL Tear", "Meniscus Tear"):
            raise ValueError("Unexpected MRNet class order")
        labels, logits = data["labels"], data["logits"]
        patient_ids = data["patient_ids"]
        if len(patient_ids) != len(labels) or len(set(patient_ids)) != len(labels):
            raise ValueError("Expected exactly one prediction row per patient")
    metrics = classification_metrics(labels, logits, args.threshold)
    report = dict(checkpoint=str(args.checkpoint.resolve()), patients=len(labels),
                  threshold=args.threshold, metrics=metrics)
    (args.output / "classification_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, value in metrics.items():
        print(f"{name:10} {value:.5f}")


if __name__ == "__main__":
    main()
