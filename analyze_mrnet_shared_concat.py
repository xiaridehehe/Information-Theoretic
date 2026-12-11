"""Reproduce MRNet shared-concat predictions and analyze view allocation."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image as _pillow_image
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from analyze_label_combinations import analyze, write_table
from data.mrnet_multilabel import read_records, split_records
from stage2 import Stage2Model
from train_stage2 import DISEASES, PLANES, DisentangleAdapter, cache_split


def ratio(a, b):
    return a / b if b else None


def metrics(labels, probability, threshold):
    positive = labels == 1
    pred = probability >= threshold
    tp = int((pred & positive).sum())
    tn = int((~pred & ~positive).sum())
    fp = int((pred & ~positive).sum())
    fn = int((~pred & positive).sum())
    se, sp = ratio(tp, tp + fn), ratio(tn, tn + fp)
    both = positive.any() and not positive.all()
    return dict(AUROC=roc_auc_score(labels, probability) if both else None,
                AP=average_precision_score(labels, probability) if positive.any() else None,
                Acc=(tp + tn) / len(labels), F1=ratio(2 * tp, 2 * tp + fp + fn), SE=se, SP=sp,
                PPV=ratio(tp, tp + fp), NPV=ratio(tn, tn + fn),
                BalancedAcc=(se + sp) / 2 if se is not None and sp is not None else None,
                prevalence=positive.mean(), TP=tp, FP=fp, TN=tn, FN=fn)


def summaries(y, probabilities, threshold):
    rows = [metrics(y[:, i], probabilities[:, i], threshold) for i in range(y.shape[1])]
    macro = {}
    for key in rows[0]:
        valid = [row[key] for row in rows if row[key] is not None]
        macro[key] = (sum(valid) if key in ("TP", "FP", "TN", "FN") else np.mean(valid)) if valid else None
    return [*rows, macro]


def bootstrap_deltas(y, variants, repeats, seed):
    rng = np.random.default_rng(seed)
    pairs = [("original", "equal"), ("original", "fixed"), ("clinical", "equal")]
    samples = {(a, b, name, metric): []
               for a, b in pairs for name in (*DISEASES, "Macro")
               for metric in ("AUROC", "AP")}
    for indices in rng.integers(0, len(y), (repeats, len(y))):
        target = y[indices]
        if np.any(target.min(axis=0) == target.max(axis=0)):
            continue
        values = {}
        for method, probs in variants.items():
            p = probs[indices]
            values[method] = np.array([
                [roc_auc_score(target[:, i], p[:, i]),
                 average_precision_score(target[:, i], p[:, i])]
                for i in range(y.shape[1])])
        for a, b in pairs:
            delta = values[a] - values[b]
            for name, row in zip((*DISEASES, "Macro"), (*delta, delta.mean(0))):
                for metric, value in zip(("AUROC", "AP"), row):
                    samples[a, b, name, metric].append(value)
    return pairs, samples


def write_curves_and_clinical(output, y, probs, w):
    roc, pr = [], []
    for method, values in probs.items():
        for i, name in enumerate(DISEASES):
            fpr, tpr, thresholds = roc_curve(y[:, i], values[:, i])
            roc.extend((method, name, a, b, c) for a, b, c in zip(fpr, tpr, thresholds))
            precision, recall, thresholds = precision_recall_curve(y[:, i], values[:, i])
            pr.extend((method, name, p, r, thresholds[j] if j < len(thresholds) else None)
                      for j, (p, r) in enumerate(zip(precision, recall)))
    write_table(output / "roc_points.csv", ("method", "class", "FPR", "TPR", "threshold"), roc)
    write_table(output / "pr_points.csv", ("method", "class", "precision", "recall", "threshold"), pr)
    refs = ([1., 1., 1.], [.3, .6, .9], [.1, .6, .9])
    rows = []
    for i, (name, ref) in enumerate(zip(DISEASES, refs)):
        w_class = w[:, i]
        share = w_class / w_class.sum(axis=-1, keepdims=True)
        ref = np.asarray(ref); ref /= ref.sum()
        dist = .5 * np.abs(share - ref).sum(axis=-1)
        score = .5 * np.abs(1/3 - ref).sum() - dist if i else dist
        pearson = np.corrcoef(w_class.mean(axis=0), ref)[0, 1] if i and np.ptp(w_class.mean(0)) else None
        rows.append((name, *w_class.mean(axis=0), *share.mean(axis=0), pearson,
                     *np.quantile(score, [.25, .5, .75]), (score > 0).mean() if i else None,
                     np.median(np.ptp(w_class, axis=1))))
    write_table(output / "clinical_summary.csv",
                ("class", "gate_ax", "gate_cor", "gate_sag", "share_ax", "share_cor", "share_sag",
                 "clinical_pearson", "tv_q25", "tv_median", "tv_q75",
                 "fraction_better_than_equal", "patient_gate_range_median"), rows)


@torch.no_grad()
def evaluate(run, root, metadata, output, device, threshold, repeats):
    saved = torch.load(run / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    if saved["experiment"] != "shared_concat" or tuple(saved["classes"]) != DISEASES:
        raise ValueError(f"Expected a legacy MRNet shared_concat checkpoint: {run}")
    state = saved["backbone"]
    sharing = "global" if sum(key.startswith("fusions.") and key.endswith(".0.weight") for key in state) == 1 else "pairwise"
    teacher = "resnet18" if next(value.shape[0] for key, value in state.items()
                                if key.startswith("predictors.") and key.endswith(".2.weight")) == 512 else "dinov2"
    backbone = DisentangleAdapter(dict(config=dict(shared_mode=sharing, teacher_model=teacher),
                                       model={k: v for k, v in state.items() if not k.startswith("shared_classifier.")}))
    backbone.load_state_dict(state)
    backbone.eval().to(device)
    train, validation = split_records(read_records(metadata))
    size, cfg, epoch = saved["size"], saved["config"], saved["epoch"]
    data, ids = cache_split(backbone, validation, root, size,
                            dict(workers=0, feature_batch_size=1), device)
    shared, specific, base, _, targets, _ = data.tensors
    del backbone
    model = Stage2Model(len(DISEASES), shared.shape[1], specific.shape[-1],
                        cfg["prototype_samples"], cfg["eps"], saved["experiment"], saved["gate_mode"]).eval()
    model.load_state_dict(saved["model"])
    result = model(shared, specific, base)
    original = result["gates"]
    with np.load(run / f"train_{epoch:03d}_gates.npz", allow_pickle=False) as archive:
        assert set(archive["patient_ids"]) == {row["Patient ID"] for row in train}
        assert tuple(archive["classes"]) == DISEASES
        train_gates = torch.from_numpy(archive["weights"][:, :, [list(archive["planes"]).index(p) for p in PLANES]])
    fixed = (train_gates / train_gates.sum(-1, keepdim=True)).mean(0)
    clinical = torch.tensor([[1., 1., 1.], [.3, .6, .9], [.1, .6, .9]])
    total = original.sum(-1, keepdim=True)
    gates = dict(original=original, equal=total.expand_as(original) / len(PLANES),
                 fixed=total * fixed, clinical=total * (clinical / clinical.sum(-1, keepdim=True)))
    output.mkdir(parents=True, exist_ok=True)
    values = model.value(specific)
    probs = {}
    for method, weights in gates.items():
        torch.testing.assert_close(weights.sum(-1), total.squeeze(-1))
        fused = (weights[..., None] * values[:, None]).flatten(2)
        fused = torch.cat((fused, shared[:, None].expand(-1, len(DISEASES), -1)), dim=-1)
        logits = torch.cat([head(fused[:, i]) for i, head in enumerate(model.heads)], dim=1)
        if method == "original":
            torch.testing.assert_close(logits, result["logits"])
        probs[method] = logits.sigmoid().numpy()
    y, scores = targets.numpy(), result["scores"].numpy()
    rows = {method: summaries(y, p, threshold) for method, p in probs.items()}
    names = (*DISEASES, "Macro")
    keys = tuple(rows["original"][0])
    write_table(output / "performance.csv", ("method", "class", *keys),
                [(method, name, *(row[k] for k in keys)) for method, rr in rows.items()
                 for name, row in zip(names, rr)])
    pairs, samples = bootstrap_deltas(y, probs, repeats, cfg["seed"])
    write_table(output / "paired_deltas.csv", ("method", "reference", "class", "metric", "delta", "lo95", "hi95", "n"),
                [(a, b, name, metric, rows[a][i][metric] - rows[b][i][metric],
                  *(np.quantile(samples[a, b, name, metric], [.025, .975])
                    if samples[a, b, name, metric] else (None, None)), len(samples[a, b, name, metric]))
                 for a,b in pairs for i,name in enumerate(names) for metric in ("AUROC", "AP")])
    write_table(output / "predictions.csv", ("patient_id", "class", "label", "prototype_score", *probs),
                [(exam, name, int(y[i, j]), scores[i, j], *(p[i, j] for p in probs.values()))
                 for i, exam in enumerate(ids) for j, name in enumerate(DISEASES)])
    gate_file = output / "validation_gates.npz"
    np.savez_compressed(gate_file, patient_ids=ids, weights=original.numpy(), classes=DISEASES, planes=PLANES)
    write_curves_and_clinical(output, y, probs, original.numpy())
    analyze(SimpleNamespace(run_dir=None, gates=gate_file, dataset="mrnet", classes=None,
                            labels_csv=None, metadata=metadata, division="test",
                            include_unobserved=False, output=output))
    mu, anchors = result["mu"], model.anchors
    cosine = torch.nn.functional.normalize(mu) @ torch.nn.functional.normalize(mu).T
    alignment = torch.nn.functional.normalize(mu) @ torch.nn.functional.normalize(anchors).T
    for name, matrix in (("prototype_cosine", cosine), ("anchor_cosine", alignment)):
        write_table(output / f"{name}.csv", ("class", *DISEASES),
                    [(disease, *matrix[i].tolist()) for i, disease in enumerate(DISEASES)])
    pair = (y[:, :, None] == 1) & (y[:, None, :] == 0)
    satisfied = scores[:, :, None] - scores[:, None, :] >= cfg["ranking_margin"]
    write_table(output / "prototype_metrics.csv",
                ("class", "norm", "sigma_mean", "sigma_min", "own_anchor_margin",
                 "positive_mean", "negative_mean", "match_auc", "positive_pairs", "satisfaction"),
                [(name, mu[i].norm().item(), result["sigma"][i].mean().item(), result["sigma"][i].min().item(),
                  alignment[i, i].item() - max(alignment[i, j].item() for j in range(len(DISEASES)) if i != j),
                  scores[y[:, i] == 1, i].mean(), scores[y[:, i] == 0, i].mean(),
                  roc_auc_score(y[:, i], scores[:, i]), pair[:, i].sum(),
                  ratio((pair[:, i] & satisfied[:, i]).sum(), pair[:, i].sum()))
                 for i, name in enumerate(DISEASES)])
    (output / "settings.json").write_text(json.dumps(dict(epoch=epoch, threshold=threshold,
        run=str(run), bootstrap_repeats=repeats, fixed_source=f"archived online training gates, epoch {epoch}",
        original_logged_auc=saved["validation"]["auc/final/Mean AUC"],
        original_recomputed_auc=rows["original"][-1]["AUROC"]), indent=2), encoding="utf-8")
    print(run.name, epoch, {method: round(rr[-1]["AUROC"], 6) for method,rr in rows.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = args.data_root / "MRNet_Multilabel_Metadata.xlsx"
    for run in args.run:
        evaluate(run, args.data_root, metadata, args.output / run.name,
                 device, args.threshold, args.bootstrap)


if __name__ == "__main__":
    main()
