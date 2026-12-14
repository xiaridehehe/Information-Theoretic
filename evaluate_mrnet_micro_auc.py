"""Compute a pooled ROC and micro-AUC from a saved MRNet evaluation epoch."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--epoch", type=int, help="Defaults to the epoch stored in best.pt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    epoch = args.epoch
    if epoch is None:
        checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True, mmap=True)
        epoch = checkpoint["epoch"]
        del checkpoint
    names = [args.run / f"{split}_{epoch:03d}_{suffix}.npz"
             for split in ("test", "validation") for suffix in ("gates", "attention")]
    source = next((path for path in names if path.is_file()), None)
    if source is None:
        parser.error(f"no saved evaluation predictions for epoch {epoch}")
    with np.load(source, allow_pickle=False) as archive:
        labels, logits = archive["labels"], archive["logits"]
        patients, diseases = archive["patient_ids"], archive["classes"]
    if (labels.shape != logits.shape or labels.shape != (len(patients), len(diseases))
            or len(set(patients)) != len(patients) or not np.isin(labels, (0, 1)).all()
            or not np.isfinite(logits).all() or np.unique(labels).size != 2):
        raise ValueError("Invalid or non-binary evaluation predictions")
    y, scores = labels.ravel(), logits.ravel()
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    micro_auc = float(roc_auc_score(y, scores))
    output = args.output or args.run / f"micro_auc_epoch_{epoch:03d}"
    output.mkdir(parents=True, exist_ok=False)
    result = dict(epoch=epoch, patients=len(patients), labels=diseases.tolist(),
                  predictions=len(y), positives=int(y.sum()), negatives=int(len(y) - y.sum()),
                  micro_auc=micro_auc, source=str(source.resolve()))
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "roc_curve.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("false_positive_rate", "true_positive_rate", "logit_threshold"))
        writer.writerows(zip(fpr, tpr, thresholds))
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.plot(fpr, tpr, label=f"Micro-AUC = {micro_auc:.5f}")
    ax.plot((0, 1), (0, 1), "--", color="0.6", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"MRNet pooled ROC | epoch {epoch}", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower right")
    fig.savefig(output / "roc_curve.png", dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
