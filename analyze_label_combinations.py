"""Analyze label combinations and view weights from model-independent exports."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np


MRNET_CLASSES = ("Abnormal", "ACL Tear", "Meniscus Tear")
MRNET_COMBINATIONS = ("000", "100", "110", "101", "111")
# CoPAS supplementary Table 7, in axial / coronal / sagittal order.
CLINICAL = {
    "mrnet": {"ACL Tear": (.3, .6, .9), "Meniscus Tear": (.1, .6, .9)},
    "kamrnet": {"Meniscus injury": (.1, .6, .9), "ACL injury": (.3, .6, .9),
                "MCL injury": (.3, .9, .6), "Cartilage injury": (.3, .6, .9)},
}


def read_labels(args, classes):
    if args.labels_csv:
        with args.labels_csv.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            missing = {args.id_column, *classes} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"Missing CSV columns: {sorted(missing)}")
            rows = [(row[args.id_column].strip(), [int(row[c]) for c in classes]) for row in reader]
    else:
        if args.dataset == "mrnet":
            from data.mrnet_multilabel import read_records
            metadata_classes = MRNET_CLASSES
        elif args.dataset == "kamrnet":
            from data.kamrnet_subset import LABEL_NAMES as metadata_classes, read_records
        else:
            raise ValueError("Other datasets require --labels-csv")
        order = [metadata_classes.index(c) for c in classes]
        rows = [(row["Patient ID"], [row["target"][i] for i in order])
                for row in read_records(args.metadata) if row["Division"] == args.division]
    labels = dict(rows)
    if len(labels) != len(rows) or not labels or "" in labels:
        raise ValueError("Labels require nonempty, unique exam IDs")
    if not np.isin(list(labels.values()), (0, 1)).all():
        raise ValueError("Every disease label must be binary")
    return labels


def best_gates(run_dir):
    candidates = []
    with (run_dir / "metrics.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if (row["split"] == "validation" and row["metric"] == "auc/final/Mean AUC"
                    and row["value"] not in ("N/A", "")):
                value = float(row["value"])
                if np.isfinite(value):
                    candidates.append((value, -int(row["epoch"])))
    if not candidates:
        raise ValueError("No validation Final Mean AUC in metrics.csv")
    epoch = -max(candidates)[1]
    return run_dir / f"validation_{epoch:03d}_gates.npz"


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def pearson(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def clinical_vector(dataset, name, planes):
    reference = CLINICAL.get(dataset, {}).get(name)
    aliases = {"ax": "ax", "axial": "ax", "cor": "cor", "coronal": "cor",
               "sag": "sag", "sagittal": "sag"}
    canonical = [aliases.get(p.lower()) for p in planes]
    if reference is None or set(canonical) != {"ax", "cor", "sag"} or len(planes) != 3:
        return None
    ordered = np.array([reference[("ax", "cor", "sag").index(p)] for p in canonical])
    return ordered / ordered.sum()


def analyze(args):
    gate_path = best_gates(args.run_dir) if args.run_dir else args.gates
    weights = None
    if gate_path:
        with np.load(gate_path, allow_pickle=False) as archive:
            ids = [str(i) for i in archive["patient_ids"]]
            classes = tuple(str(c) for c in archive["classes"])
            planes = tuple(str(p) for p in archive["planes"])
            weights = archive["weights"].astype(np.float64)
        if (not ids or len(set(ids)) != len(ids) or not classes or not planes
                or len(set(classes)) != len(classes) or len(set(planes)) != len(planes)
                or weights.shape != (len(ids), len(classes), len(planes))
                or not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("Invalid IDs, axis names or weights in the gate archive")
    elif args.classes:
        classes = tuple(args.classes)
    else:
        raise ValueError("Supply --gates, --run-dir, or --classes for a counts-only analysis")
    if args.dataset == "mrnet":
        if set(classes) != set(MRNET_CLASSES) or len(classes) != len(MRNET_CLASSES):
            raise ValueError("MRNet requires Abnormal, ACL Tear and Meniscus Tear")
        if weights is not None:
            weights = weights[:, [classes.index(name) for name in MRNET_CLASSES]]
        classes = MRNET_CLASSES
    labels = read_labels(args, classes)
    if weights is None:
        ids = list(labels)
    unknown = set(ids) - labels.keys()
    if unknown:
        raise ValueError(f"{len(unknown)} exported IDs missing from labels, e.g. {sorted(unknown)[:3]}")
    y = np.asarray([labels[i] for i in ids], dtype=int)
    codes = np.array(["".join(map(str, row)) for row in y])
    if args.dataset == "mrnet":
        combinations = MRNET_COMBINATIONS
    elif args.include_unobserved:
        if len(classes) > 16:
            raise ValueError("--include-unobserved supports up to 16 labels")
        combinations = ["".join(bits) for bits in product("01", repeat=len(classes))]
    else:
        combinations = sorted(set(codes))

    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "combinations.csv", ("combination", "n_exams", *classes),
                [(code, int((codes == code).sum()), *map(int, code)) for code in combinations])
    outside = int((~np.isin(codes, combinations)).sum())
    print(f"{len(ids)} exams | {len(combinations)} combinations | {outside} outside requested combinations")
    print("Label order: " + " / ".join(classes))
    if weights is None:
        return
    print(f"Gate source: {gate_path}")
    total = weights.sum(axis=-1, keepdims=True)
    shares = np.divide(weights, total, out=np.full_like(weights, np.nan), where=total > 0)
    uniform = 1 / len(planes)
    group_rows, correlations, contrasts = [], [], []
    for i, disease in enumerate(classes):
        reference = clinical_vector(args.dataset, disease, planes)
        for code in combinations:
            mask = codes == code
            valid = mask & (total[:, i, 0] > 0)
            clinical = None
            if reference is not None and valid.any():
                baseline = .5 * np.abs(uniform - reference).sum()
                improvement = baseline - .5 * np.abs(shares[valid, i] - reference).sum(axis=1)
                clinical = float(np.median(improvement))
            for j, plane in enumerate(planes):
                group_rows.append((code, disease, plane, int(mask.sum()), int(valid.sum()),
                                   weights[mask, i, j].mean() if mask.any() else None,
                                   shares[valid, i, j].mean() if valid.any() else None, clinical))
        for j, plane in enumerate(planes):
            valid = total[:, i, 0] > 0
            correlations.append((disease, plane, len(ids), int(valid.sum()),
                                 pearson(weights[:, i, j], y[:, i]),
                                 pearson(shares[valid, i, j], y[valid, i])))
            for negative in combinations:
                if negative[i] != "0":
                    continue
                positive = negative[:i] + "1" + negative[i+1:]
                a, b = (codes == negative) & valid, (codes == positive) & valid
                if a.any() and b.any() and positive in combinations:
                    contrasts.append((disease, plane, negative, positive, int(a.sum()), int(b.sum()),
                                      shares[b, i, j].mean() - shares[a, i, j].mean()))
    write_table(args.output / "combination_weights.csv",
                ("combination", "class", "plane", "n_exams", "n_valid_shares",
                 "mean_gate", "mean_share", "median_clinical_improvement"), group_rows)
    write_table(args.output / "label_correlations.csv",
                ("class", "plane", "n_exams", "n_valid_shares", "gate_pearson", "share_pearson"), correlations)
    write_table(args.output / "controlled_label_contrasts.csv",
                ("class", "plane", "negative_combination", "positive_combination",
                 "n_negative", "n_positive", "mean_share_delta"), contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mrnet", "kamrnet", "generic"), required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--metadata", type=Path)
    inputs.add_argument("--labels-csv", type=Path)
    gates = parser.add_mutually_exclusive_group(required=True)
    gates.add_argument("--gates", type=Path)
    gates.add_argument("--run-dir", type=Path, help="Select saved gates at the best validation Final Mean AUC")
    gates.add_argument("--classes", nargs="+", help="Counts only, for models without gates")
    parser.add_argument("--id-column", default="patient_id")
    parser.add_argument("--division", choices=("train", "test"), default="test",
                        help="For workbook inputs, test is the existing validation split")
    parser.add_argument("--include-unobserved", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        analyze(args)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
