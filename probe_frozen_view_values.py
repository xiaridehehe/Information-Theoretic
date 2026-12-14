"""Frozen per-view Value probes and exact unweighted three-view coalition diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_stage2_contribution import (
    ContributionStage2, DISEASES, DisentangleAdapter, PLANES, features, image_batches, read_records, split_records,
)


@torch.inference_mode()
def collect(model, backbone, rows, root, cfg, size, device, evaluate):
    values, labels, ids, coalitions = [], [], [], []
    batches = image_batches(rows, root, size, dict(cfg, workers=0, feature_batch_size=2))
    for shared, specific, base, y, patients in features(backbone, batches, device, True, None):
        value = model.value(specific)
        values.append(value.cpu().numpy())
        labels.append(y.cpu().numpy())
        ids.extend(patients)
        if evaluate:
            z, _ = model.masked_logits(shared, value, base, model.coalitions.unsqueeze(0))
            coalitions.append(z.cpu().numpy())
    return np.concatenate(values), np.concatenate(labels), np.asarray(ids), coalitions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "stage1-checkpoint", "data-root", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg, size = state["config"], state["size"]
    if cfg["prediction_mode"] != "shared_concat" or tuple(state["planes"]) != tuple(PLANES):
        raise ValueError("Expected shared_concat and the original view order")
    ref = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    backbone = DisentangleAdapter(ref, load_weights=False)
    backbone.load_state_dict(state["backbone"])
    # Only the trained Value projection and the disease heads enter the analysis.
    model = ContributionStage2(len(DISEASES), 512, cfg)
    for key in ("heads", "value"):
        module = getattr(model, key)
        module.load_state_dict({k[len(key)+1:]:v for k,v in state["model"].items() if k.startswith(key+".")})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for module in (model, backbone):
        module.eval().requires_grad_(False).to(device)
    report=dict(checkpoint=str(args.checkpoint),epoch=state["epoch"],planes=list(PLANES),results={})
    del state, ref
    train,test=split_records(read_records(args.data_root/"MRNet_Multilabel_Metadata.xlsx"))
    x,y,ids,_=collect(model,backbone,train,args.data_root,cfg,size,device,False)
    print("extracted train",len(ids),flush=True)
    v,t,tids,z=collect(model,backbone,test,args.data_root,cfg,size,device,True)
    z=np.concatenate(z)
    score=np.zeros((len(t),3,2))
    report["train_n"],report["test_n"]=len(ids),len(tids)
    report["split_hash"]=hashlib.sha256(json.dumps(sorted((str(i),list(map(int,row))) for i,row in zip(ids,y))+
                                                 sorted((str(i),list(map(int,row))) for i,row in zip(tids,t))).encode()).hexdigest()
    for j in (1,2):
        for k in range(3):
            head=make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver="lbfgs",max_iter=2000,tol=1e-6))
            head.fit(x[:,k],y[:,j])
            score[:,k,j-1]=head.decision_function(v[:,k])
        auc=roc_auc_score(t[:,j],z[:,7,j])
        utility=-(np.logaddexp(0,z[:,:,j])-t[:,j,None]*z[:,:,j])
        phi=utility@model.shapley_coefficients.cpu().numpy()
        np.testing.assert_allclose(phi.sum(1),utility[:,7]-utility[:,0],atol=3e-6)
        report["results"][DISEASES[j]]=dict(probe=[roc_auc_score(t[:,j],score[:,k,j-1]) for k in range(3)],
            full=auc,drop=[auc-roc_auc_score(t[:,j],z[:,7^(1<<k),j]) for k in range(3)],phi=phi.mean(0).tolist())
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(args.output/"paired.npz",ids=tids,labels=t,scores=score,coalition_logits=z)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
