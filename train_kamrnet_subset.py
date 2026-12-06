"""Run the existing two-stage trainers on the six-label KAMRNet DICOM split."""
import argparse
import sys
from pathlib import Path

from data.kamrnet_subset import DEFAULT_DATA_ROOT, LABEL_NAMES, KAMRNetDicomDataset, read_records

import torch
from sklearn.metrics import roc_auc_score


def auc_by_label(labels, scores):
    aucs = {
        name: float(roc_auc_score(labels[:, i], scores[:, i]))
        if labels[:, i].min() != labels[:, i].max() else None
        for i, name in enumerate(LABEL_NAMES)
    }
    valid = [value for value in aucs.values() if value is not None]
    return {**aucs, "Mean AUC": sum(valid) / len(valid) if valid else None}


def patient_holdout(records, order, count):
    groups = set()
    sizes = {}
    for row in records:
        group = row["Patient Group"]
        sizes[group] = sizes.get(group, 0) + 1
    held_out = 0
    for i in order:
        group = records[i]["Patient Group"]
        if group not in groups:
            groups.add(group)
            held_out += sizes[group]
            if held_out >= count:
                break
    fit, validation = [], []
    for row in records:
        (validation if row["Patient Group"] in groups else fit).append(row)
    return fit, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "stage2", "prepare"))
    if len(sys.argv) <= 1 or sys.argv[1] not in ("stage1", "stage2", "prepare"):
        parser.parse_args()
    stage = sys.argv.pop(1)
    if stage == "prepare":
        parser = argparse.ArgumentParser(description="Create architecture metadata for ImageNet-only runs")
        parser.add_argument("--output", type=Path, default=Path("runs/kamrnet_architectures"))
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=True)
        for mode in ("global", "pairwise"):
            path = args.output / f"{mode}-resnet.pt"
            if not path.exists():
                torch.save(dict(size=256, config=dict(shared_mode=mode, teacher_model="resnet18")), path)
            print(path)
        return

    # Bind the dataset and metric dependencies only in this launcher process.
    if stage == "stage1":
        import train_stage1_disentangle as trainer
    else:
        import train_stage2 as trainer
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    options.add_argument("--metadata", type=Path)
    location, _ = options.parse_known_args()
    trainer.DEFAULT_DATA_ROOT = DEFAULT_DATA_ROOT
    trainer.MRNetDataset = KAMRNetDicomDataset
    trainer.read_records = read_records
    trainer.DISEASES = LABEL_NAMES
    trainer.auc_by_label = auc_by_label
    if location.metadata is None:
        sys.argv += ["--metadata", str(location.data_root / "data_split.xlsx")]
    if stage == "stage1":
        trainer.main(grouped_holdout=patient_holdout)
    else:
        trainer.main()


if __name__ == "__main__":
    main()
