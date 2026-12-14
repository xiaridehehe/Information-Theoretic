"""Paired, inference-only D2 concatenation ablation on the MRNet workbook test split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from train_global_resnet_contribution_clinical import (
    ClinicalStage2, DISEASES, DisentangleAdapter, PLANES, features, image_batches, read_records, split_records,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.run / "best.pt", weights_only=True, map_location="cpu")
    cfg = state["config"]
    if cfg["prototype_mode"] != "D2_feature_fusion_adaptive":
        raise ValueError("Expected clinical D2")
    epoch = state["epoch"]
    ref = torch.load(args.stage1_checkpoint, weights_only=True, map_location="cpu")
    backbone = DisentangleAdapter(ref, load_weights=False)
    del ref
    backbone.load_state_dict(state["backbone"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone.eval().to(device)
    model = ClinicalStage2(3, 512, cfg)
    model.load_state_dict(state["model"])
    model.eval().to(device)
    size = state["size"]
    del state
    _, test = split_records(read_records(args.data_root / "MRNet_Multilabel_Metadata.xlsx"))
    loader = image_batches(test, args.data_root, size, dict(cfg, workers=0))
    ids, ys, gs = [], [], []
    pred = {k: [] for k in ("gated", "concat_value", "concat_raw")}
    for shared, specific, base, labels, patients in features(backbone, loader, device, True, None):
        result = model(shared, specific, base)
        pred["gated"].append(result["logits"].cpu().numpy())
        for key, value in (("concat_value", result["values"]), ("concat_raw", specific)):
            logits = model.heads_forward(shared, value[:, None].expand(-1, 3, -1, -1))
            pred[key].append(logits.cpu().numpy())
        ids.extend(patients)
        ys.append(labels.cpu().numpy())
        gs.append(result["gates"].cpu().numpy())
    y, gates = np.concatenate(ys), np.concatenate(gs)
    pred = {k: np.concatenate(v) for k, v in pred.items()}
    with np.load(args.run / f"test_{epoch:03d}_gates.npz") as archive:
        np.testing.assert_array_equal(ids, archive["patient_ids"])
        np.testing.assert_array_equal(y, archive["labels"])
        saved_auc = roc_auc_score(y, archive["logits"], average=None)
    report = dict(epoch=epoch, patients=len(ids), diseases=list(DISEASES), views=list(PLANES),
                  gate_mean=gates.mean(0).tolist(), gate_above_099=(gates>.99).mean(0).tolist(),
                  archived_auc=saved_auc.tolist(), metrics={})
    for name, z in pred.items():
        auc = roc_auc_score(y, z, average=None)
        report["metrics"][name] = dict(auc=auc.tolist(), macro_auc=float(auc.mean()),
            mAP=float(average_precision_score(y,z)), macro_f1=float(f1_score(y,z>=0,average="macro")),
            micro_f1=float(f1_score(y,z>=0,average="micro")), bce=float((np.logaddexp(0,z)-y*z).mean()),
            threshold_flips=int(np.sum((z>=0)!=(pred["gated"]>=0))))
    # Paired patient bootstrap with the same indices for both predictions.
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(1000):
        idx = rng.integers(len(y), size=len(y))
        if np.any(np.ptp(y[idx],axis=0)==0):
            continue
        delta.append(roc_auc_score(y[idx],pred["concat_value"][idx])-roc_auc_score(y[idx],pred["gated"][idx]))
    report["concat_value_macro_auc_delta_ci95"] = np.quantile(delta,[.025,.975]).tolist()
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output/"paired_predictions.npz",patient_ids=ids,labels=y,gates=gates,**pred)
    summary = json.dumps(report,indent=2)
    (args.output/"comparison.json").write_text(summary)
    print(summary,flush=True)


if __name__ == "__main__":
    main()

