"""Offline MRNet view interventions using existing Stage 1 and Stage 2 checkpoints."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

from PIL import Image as _pillow_image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data.mrnet_multilabel import DEFAULT_DATA_ROOT, MRNetDataset, read_records, split_records
from data.packed_views import collate_packed_views
from stage1 import Stage1Model
from stage2 import Stage2Model
from stage2_v2 import RelationStage2Model
from train_stage2 import DISEASES, DIRECT_EXPERIMENTS, PLANES, RELATION_EXPERIMENTS, DisentangleAdapter


VIEWS = ("A", "C", "S")
METRICS = ("all", "specific", "ungated", "shapley", "weight")
GROUPS = ("all", "positive", "negative")
COALITIONS = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def build(checkpoint, stage1_path, device):
    saved = load(checkpoint)
    experiment = saved["experiment"]
    config = saved["config"]
    if tuple(saved["classes"]) != DISEASES or tuple(saved.get("planes", PLANES)) != PLANES:
        raise ValueError(f"{checkpoint}: expected MRNet label and view ordering")
    if experiment == "shared_only":
        raise ValueError(f"{checkpoint}: Shared Only has no prototype or view gates")
    gate = saved.get("gate_mode", "cosine" if experiment in (*DIRECT_EXPERIMENTS, *RELATION_EXPERIMENTS,
                                                           "residual_cosine") else "dot")
    if gate not in ("dot", "cosine", "ones"):
        raise ValueError(f"{checkpoint}: {gate} is incompatible with independent sigmoid intervention")
    if stage1_path and digest(stage1_path) != saved.get("stage1_sha256"):
        raise ValueError(f"{checkpoint}: Stage 1 SHA-256 mismatch")
    reference = load(stage1_path) if stage1_path else None
    state = saved.get("backbone")
    if state is None and reference is None and experiment != "imagenet":
        raise ValueError(f"{checkpoint}: specify the original Stage 1 checkpoint")
    label_free_state = state is not None and any(k.startswith("fusions.") for k in state)
    if label_free_state or (reference and "shared_mode" in reference["config"]):
        if reference is None:
            fusion_count = sum(k.startswith("fusions.") and k.endswith(".0.weight") for k in state)
            teacher_dim = next(v.shape[0] for k, v in state.items()
                               if k.startswith("predictors.") and k.endswith(".2.weight"))
            reference = {"config": {"shared_mode": "global" if fusion_count == 1 else "pairwise",
                                    "teacher_model": {512: "resnet18", 384: "dinov2"}[teacher_dim]}}
        backbone = DisentangleAdapter(reference, load_weights=state is None)
    else:
        backbone = Stage1Model(pretrained=False)
        if state is None and reference is not None:
            backbone.load_state_dict(reference["model"])
    if state is not None:
        backbone.load_state_dict(state)
    elif experiment == "imagenet":
        raise ValueError(f"{checkpoint}: expected saved ImageNet backbone weights")
    fusion = experiment if experiment in DIRECT_EXPERIMENTS else saved.get("fusion", "residual")
    model_state = saved["model"]
    classes, dim = model_state["anchors"].shape
    specific_dim = model_state["key.weight"].shape[1]
    if "global_relation" in model_state:
        model = RelationStage2Model(classes, dim, specific_dim, config=config,
                                    gate_mode=gate, classification=fusion)
    else:
        model = Stage2Model(classes, dim, specific_dim, config["prototype_samples"], config["eps"],
                            classification=fusion, gate_mode=gate)
    model.load_state_dict(model_state)
    size = saved.get("size") or (reference and reference.get("size"))
    if not size:
        raise ValueError(f"{checkpoint}: input size missing")
    return backbone.eval().to(device), model.eval().to(device), size, saved["epoch"]


def fuse(backbone, shared_views):
    if isinstance(backbone, DisentangleAdapter):
        groups = [backbone.fusions[key](torch.cat([shared_views[v] for v in views], dim=1))
                  for key, views in backbone.groups.items()]
        return torch.stack(groups).mean(0)
    return backbone.shared_fusion(torch.cat(tuple(shared_views.values()), dim=1))


def predict(model, shared, values, base, gates, mask):
    # Mask after the Value projection to exclude its bias on the missing view.
    weighted = (values[:, None] * gates[..., None]).masked_fill(~mask[..., None], 0)
    features = weighted.flatten(2)
    if model.classification == "shared_concat":
        features = torch.cat((features, shared[:, None].expand(-1, gates.shape[1], -1)), dim=-1)
    logits = torch.cat([head(features[:, i]) for i, head in enumerate(model.heads)], dim=1)
    return logits + base if model.classification == "residual" else logits


def intervention(backbone, model, slices, counts, labels, force_equal=False):
    shared_views = backbone._by_plane(slices, counts, backbone.shared_encoders)
    specific_views = backbone._by_plane(slices, counts, backbone.specific_encoders)
    return feature_intervention(backbone, model, shared_views, specific_views, labels, force_equal)


def feature_intervention(backbone, model, shared_views, specific_views, labels, force_equal=False):
    shared = fuse(backbone, shared_views)
    specific = torch.stack([specific_views[v] for v in PLANES], dim=1)
    base = backbone.shared_classifier(shared)
    native = model(shared, specific, base)
    gates = torch.ones_like(native["gates"]) if force_equal else native["gates"]
    full_mask = torch.ones_like(gates, dtype=torch.bool)
    values = model.value(specific)

    def logits(mask=full_mask, gate=gates, shared_feature=shared, base_logits=base):
        return predict(model, shared_feature, values, base_logits, gate, mask)

    def loss(z):
        return F.binary_cross_entropy_with_logits(z, labels, reduction="none")

    full = logits()
    if not force_equal:
        torch.testing.assert_close(full, native["logits"])
    full_loss = loss(full)
    equal = logits(gate=torch.ones_like(gates))
    shared_component = logits(mask=~full_mask)
    shared_only = base if model.classification == "residual" else shared_component
    zero_shared, zero_base = torch.zeros_like(shared), torch.zeros_like(base)
    specific_only = logits(shared_feature=zero_shared, base_logits=zero_base)
    variants = dict(full=full, shared_only=shared_only, specific_only=specific_only, equal_gate=equal,
                    no_specific=shared_component)
    coalition_losses = {}
    for group in COALITIONS:
        mask = torch.zeros_like(full_mask)
        mask[..., list(group)] = True
        coalition_losses[group] = loss(logits(mask=mask))
    whole_delta, specific_delta, ungated_delta, shapley = [], [], [], []
    gate_drift, query_drift, base_drift, fusion_drift = [], [], [], []
    for i, plane in enumerate(PLANES):
        mask = full_mask.clone()
        mask[..., i] = False
        removed = {v: torch.zeros_like(x) if v == plane else x for v, x in shared_views.items()}
        masked_shared = fuse(backbone, removed)
        masked_base = backbone.shared_classifier(masked_shared)
        masked_specific = specific.clone()
        masked_specific[:, i] = 0
        masked_output = model(masked_shared, masked_specific, masked_base)
        updated = masked_output["gates"]
        if force_equal:
            updated = torch.ones_like(updated)
        all_logits = logits(mask, updated, masked_shared, masked_base)
        all_fixed_logits = logits(mask, gates, masked_shared, masked_base)
        private_logits = logits(mask)
        private_recomputed = model(shared, masked_specific, base)
        private_gates = gates if force_equal else private_recomputed["gates"]
        variants[f"remove_all_{plane}"] = all_logits
        variants[f"remove_all_fixed_gate_{plane}"] = all_fixed_logits
        variants[f"remove_specific_{plane}"] = private_logits
        variants[f"remove_specific_recomputed_gate_{plane}"] = logits(mask, private_gates)
        remaining = (updated - gates).abs().masked_fill(~mask, 0)
        gate_drift.append(remaining.amax(-1))
        query = model.query(native.get("dynamic_mu", native["mu"]))
        masked_query = model.query(masked_output.get("dynamic_mu", masked_output["mu"]))
        query_drift.append((masked_query - query).norm(dim=-1).expand_as(base))
        base_drift.append((masked_base - base).abs())
        fusion_drift.append((masked_shared - shared).norm(dim=-1))
        whole_delta.append(loss(all_logits) - full_loss)
        specific_delta.append(loss(private_logits) - full_loss)
        ungated_delta.append(loss(logits(mask, torch.ones_like(gates))) - loss(equal))
        contributions = []
        for group in COALITIONS:
            if i not in group:
                weight = math.factorial(len(group)) * math.factorial(2 - len(group)) / 6
                contributions.append(weight * (coalition_losses[group] -
                                               coalition_losses[tuple(sorted((*group, i)))]))
        shapley.append(sum(contributions))
    torch.testing.assert_close(sum(shapley), coalition_losses[()] - full_loss, atol=2e-6, rtol=1e-5)
    for key, index in (("highest", gates.argmax(-1)), ("lowest", gates.argmin(-1))):
        mask = full_mask.clone().scatter_(-1, index[..., None], False)
        variants[f"remove_{key}_weight"] = logits(mask)
    features = dict(shared_views=torch.stack([shared_views[v] for v in PLANES], 1),
                    specific_views=specific, shared=shared, prototypes=native["mu"].expand(len(labels), -1, -1),
                    effective_prototypes=native.get("dynamic_mu", native["mu"].expand(len(labels), -1, -1)),
                    base=base, specific_residual=full - shared_only, conditional_specific_delta=full - shared_component,
                    final=full, coalition_bce=torch.stack([coalition_losses[g] for g in COALITIONS], -1),
                    retained_gate_drift=torch.stack(gate_drift, -1),
                    prototype_drift=torch.stack(query_drift, -1),
                    base_drift=torch.stack(base_drift, -1), fusion_drift=torch.stack(fusion_drift, -1))
    return {**{key: torch.stack(values, -1) for key, values in
               zip(METRICS[:-1], (whole_delta, specific_delta, ungated_delta, shapley))},
            "weight": gates, **features,
            **{f"logits_{key}": value for key, value in variants.items()}}


@torch.inference_mode()
def collect(args, records, checkpoint, stage1_path, force_equal=False):
    backbone, model, size, epoch = build(checkpoint, stage1_path, args.device)
    dataset = MRNetDataset(records, args.data_root, size)
    batches = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                         collate_fn=collate_packed_views)
    patients, targets, chunks = [], [], {}
    for step, (slices, counts, labels, ids) in enumerate(batches, 1):
        result = intervention(backbone, model, slices.to(args.device), counts,
                              labels.to(args.device), force_equal)
        patients.extend(ids)
        targets.append(labels.numpy())
        for key, value in result.items():
            chunks.setdefault(key, []).append(value.cpu().numpy())
        if step == 1 or step % 20 == 0 or step == len(batches):
            print(f"{checkpoint.parent.name}: {len(patients)}/{len(dataset)} exams", flush=True)
    data = {key: np.concatenate(value) for key, value in chunks.items()}
    return np.asarray(patients), np.concatenate(targets), data, epoch, model.classification, model.gate_mode


@torch.inference_mode()
def replay(args, records, checkpoint, stage1_path):
    """Replay the analysis from cached per-view features without decoding the MRIs."""
    backbone, model, _, epoch = build(checkpoint, stage1_path, args.device)
    with np.load(args.feature_cache, allow_pickle=False) as cache:
        ids, labels = cache["patient_ids"], cache["labels"]
        expected = {row["Patient ID"]: row["target"] for row in records}
        if (len(ids) != len(expected) or set(ids) != expected.keys()
                or tuple(cache["classes"]) != DISEASES or tuple(cache["planes"]) != PLANES):
            raise ValueError("Feature cache does not match the requested MRNet split")
        np.testing.assert_array_equal(labels, [expected[patient] for patient in ids])
        inputs = [{plane: torch.from_numpy(cache[key][:, i]).to(args.device)
                   for i, plane in enumerate(PLANES)} for key in ("shared_views", "specific_views")]
        result = feature_intervention(backbone, model, *inputs, torch.from_numpy(labels).to(args.device))
        data = {key: value.cpu().numpy() for key, value in result.items()}
        for key in ("final", "weight", "shared"):
            np.testing.assert_allclose(data[key], cache[key], rtol=2e-4, atol=2e-4,
                                       err_msg=f"Feature cache does not reproduce {key}")
    return ids, labels, data, epoch, model.classification, model.gate_mode


@torch.inference_mode()
def gate_controls(args, data, model, training_rank):
    shared, specific, base, gates = (torch.from_numpy(data[key]).to(args.device)
                                     for key in ("shared", "specific_views", "base", "weight"))
    values = model.value(specific)
    mask = torch.ones_like(gates, dtype=torch.bool)

    def logits(gate, keep=mask):
        return predict(model, shared, values, base, gate, keep).cpu().numpy()

    data["logits_patient_disease_mean_gate"] = logits(gates.mean(1, keepdim=True).expand_as(gates))
    acl, meniscus = DISEASES.index("ACL Tear"), DISEASES.index("Meniscus Tear")
    swapped = gates.clone()
    swapped[:, [acl, meniscus]] = gates[:, [meniscus, acl]]
    data["logits_swap_acl_meniscus_gate"] = logits(swapped)
    for name, index in (("highest", training_rank[-1]), ("lowest", training_rank[0])):
        keep = mask.clone()
        keep[..., index] = False
        data[f"logits_remove_global_{name}_weight"] = logits(gates, keep)
    rng = np.random.default_rng(args.seed)
    random_logits, shuffled_logits, disease_logits = [], [], []
    random_views, donor_patients, donor_diseases = [], [], []
    count, classes = gates.shape[:2]
    permutations = np.array([p for p in itertools.permutations(range(classes)) if p != tuple(range(classes))])
    patient_indices = torch.arange(count, device=args.device)[:, None]
    for _ in range(args.random_repeats):
        dropped = rng.integers(0, len(PLANES), size=(count, classes))
        keep = mask.clone().scatter_(-1, torch.from_numpy(dropped).to(args.device)[..., None], False)
        random_logits.append(logits(gates, keep))
        random_views.append(dropped)
        donors = np.stack([rng.permutation(count) for _ in range(classes)], axis=1)
        shuffled = gates[torch.from_numpy(donors).to(args.device), torch.arange(classes, device=args.device)]
        shuffled_logits.append(logits(shuffled))
        donor_patients.append(donors)
        donors = permutations[rng.integers(len(permutations), size=count)]
        disease_logits.append(logits(gates[patient_indices, torch.from_numpy(donors).to(args.device)]))
        donor_diseases.append(donors)
    data["logits_remove_random_specific"] = np.stack(random_logits, axis=-1)
    data["logits_shuffle_patient_gate"] = np.stack(shuffled_logits, axis=-1)
    data["logits_shuffle_disease_gate"] = np.stack(disease_logits, axis=-1)
    data["random_removed_view_index"] = np.stack(random_views, axis=-1)
    data["shuffled_gate_source_patient_index"] = np.stack(donor_patients, axis=-1)
    data["shuffled_gate_source_disease_index"] = np.stack(donor_diseases, axis=-1)


@torch.inference_mode()
def training_gate_order(args, checkpoint, records, model, backbone, size):
    if args.training_gates:
        with np.load(args.training_gates, allow_pickle=False) as archive:
            ids = archive["patient_ids"]
            planes = list(archive["planes"])
            if (len(ids) != len(records) or set(ids) != {row["Patient ID"] for row in records}
                    or tuple(archive["classes"]) != DISEASES or set(planes) != set(PLANES)):
                raise ValueError("Training gate archive must contain exactly the workbook train split")
            weights = archive["weights"][:, :, [planes.index(v) for v in PLANES]]
        source = str(args.training_gates)
        kind = "provided_training_archive"
    else:
        dataset = MRNetDataset(records, args.data_root, size)
        batches = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                             collate_fn=collate_packed_views)
        chunks = []
        for step, (slices, counts, _, _) in enumerate(batches, 1):
            features = backbone(slices.to(args.device), counts)
            specific = torch.stack([features["specific"][v] for v in PLANES], dim=1)
            result = model(features["global_shared"], specific, features["base_logits"])
            chunks.append(result["gates"].cpu().numpy())
            if step % 50 == 0 or step == len(batches):
                print(f"Training gate reference: {step}/{len(batches)} batches", flush=True)
        weights = np.concatenate(chunks)
        source = str(checkpoint)
        kind = "checkpoint_inference_on_training_split"
    if weights.shape != (len(records), len(DISEASES), len(PLANES)) or not np.isfinite(weights).all():
        raise ValueError("Training gate reference has invalid values or shape")
    mean = weights.astype(float).mean(axis=(0, 1))
    order = np.argsort(mean, kind="stable")
    info = dict(source=source, source_type=kind, n_training_patients=len(records),
                mean_weight=dict(zip(PLANES, mean.tolist())),
                descending_order=[PLANES[i] for i in order[::-1]],
                highest_near_tie=bool(mean[order[-1]] - mean[order[-2]] <= args.weight_gap),
                lowest_near_tie=bool(mean[order[1]] - mean[order[0]] <= args.weight_gap),
                exact_tie_rule="Highest uses the last tied view and lowest the first in ax, cor, sag order")
    return order, info


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def group_mask(labels, group):
    return {"all": np.ones(len(labels), dtype=bool), "positive": labels == 1,
            "negative": labels == 0}[group]


def stats(values, repeats, rng):
    count = len(values)
    keys = ("mean", "median", "std", "q25", "q75", "ci_low", "ci_high")
    if not count:
        return {"n": 0, **dict.fromkeys(keys)}
    boot = np.asarray([rng.choice(values, count, replace=True).mean() for _ in range(repeats)])
    quantiles = np.quantile(values, [.25, .5, .75])
    interval = np.quantile(boot, [.025, .975])
    return dict(n=count, mean=float(values.mean()), median=float(quantiles[1]),
                std=float(values.std(ddof=1)) if count > 1 else None,
                q25=float(quantiles[0]), q75=float(quantiles[2]),
                ci_low=float(interval[0]), ci_high=float(interval[1]))


def correlation(a, b):
    if len(a) < 2 or not np.ptp(a) or not np.ptp(b):
        return None, None
    return float(spearmanr(a, b).statistic), float(kendalltau(a, b).statistic)


def proportion(mask):
    return float(np.mean(mask)) if len(mask) else None


def gate_association(values, weights, args):
    correlations = [correlation(x, w) for x, w in zip(values, weights)]
    defined = [pair for pair in correlations if pair[0] is not None]
    value_top = values == values.max(axis=1, keepdims=True)
    weight_top = weights == weights.max(axis=1, keepdims=True)
    unique = (value_top.sum(1) == 1) & (weight_top.sum(1) == 1)
    associated = (value_top & weight_top).any(1)
    rows = np.arange(len(weights))
    distinct = unique_extremes(weights)
    first, last = weights.argmax(1), weights.argmin(1)
    high, low = values[rows, first][distinct], values[rows, last][distinct]
    return dict(n=len(values), correlations_defined=len(defined),
                correlations_undefined=len(values) - len(defined),
                contribution_all_equal=int((np.ptp(values, axis=1) == 0).sum()),
                weight_all_equal=int((np.ptp(weights, axis=1) == 0).sum()),
                mean_within_patient_spearman=float(np.mean([x[0] for x in defined])) if defined else None,
                mean_within_patient_kendall=float(np.mean([x[1] for x in defined])) if defined else None,
                by_view={v: dict(zip(("spearman", "kendall"), correlation(values[:, i], weights[:, i])))
                         for i, v in enumerate(PLANES)},
                unique_max_n=int(unique.sum()), top1_agreement=proportion(associated[unique]),
                top_set_overlap=proportion(associated),
                contribution_gap_with_close_weights=proportion((np.ptp(values, axis=1) >= args.contribution_gap)
                                                                & (np.ptp(weights, axis=1) <= args.weight_gap)),
                unique_extremes_n=int(distinct.sum()),
                mean_remove_high=float(high.mean()) if len(high) else None,
                mean_remove_low=float(low.mean()) if len(low) else None,
                mean_high_minus_low=float((high - low).mean()) if len(high) else None)


def unique_extremes(weights):
    return (((weights == weights.max(1, keepdims=True)).sum(1) == 1)
            & ((weights == weights.min(1, keepdims=True)).sum(1) == 1))


def clinical_config(path, include_abnormal=False):
    if not path:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for disease, tiers in raw.items():
        if (disease == "Abnormal" and not include_abnormal) or tiers is None or tiers == []:
            continue
        if disease not in DISEASES or not isinstance(tiers, list):
            raise ValueError(f"Invalid clinical preference for {disease}")
        rank = {}
        for i, tier in enumerate(tiers):
            tier = [tier] if isinstance(tier, str) else tier
            if not isinstance(tier, list) or not tier or any(not isinstance(v, str) for v in tier):
                raise ValueError(f"Invalid clinical tier for {disease}: {tier}")
            for view in tier:
                view = view.lower()
                view = {"a": "ax", "c": "cor", "s": "sag"}.get(view, view)
                if view not in PLANES or view in rank:
                    raise ValueError(f"Invalid or duplicate clinical view for {disease}: {view}")
                rank[view] = -i
        if rank:
            result[disease] = rank
    return result


def clinical_agreement(rank, values):
    ordered = [(PLANES.index(v), value) for v, value in rank.items()]
    comparisons = [(np.sign(a - b), np.sign(values[i] - values[j]))
                   for (i, a), (j, b) in itertools.combinations(ordered, 2) if a != b]
    x, y = zip(*ordered)
    spearman, kendall = correlation(np.asarray(y), values[list(x)])
    return dict(spearman=spearman, kendall=kendall, ordered_pairs=len(comparisons),
                exact_order_matches=sum(a == b for a, b in comparisons),
                observed_ties=sum(b == 0 for _, b in comparisons),
                partial_order_agreement=(sum(a == b for a, b in comparisons) / len(comparisons)
                                         if comparisons else None))


def weighted_auc(y, scores, counts):
    """Tie-aware AUC for each patient-resampling count vector."""
    order = np.argsort(scores, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    ordered = counts[:, order]
    positives = np.add.reduceat(ordered * y[order], boundaries, axis=1)
    negatives = np.add.reduceat(ordered * (1 - y[order]), boundaries, axis=1)
    denominator = positives.sum(1) * negatives.sum(1)
    wins = (positives * (negatives.cumsum(axis=1) - .5 * negatives)).sum(1)
    return np.divide(wins, denominator, out=np.full(len(counts), np.nan), where=denominator > 0)


def interval(draws):
    valid = draws[np.isfinite(draws)]
    return (*[float(x) for x in np.quantile(valid, [.025, .975])], len(valid)) if len(valid) else (None, None, 0)


def classify_report(args, labels, data):
    """Use the same patient bootstrap draws for every disease and condition."""
    rng = np.random.default_rng(args.seed)
    n = len(labels)
    counts = np.vstack((np.ones(n, dtype=np.int32),
                        rng.multinomial(n, np.full(n, 1 / n), size=args.bootstrap).astype(np.int32)))
    eligible = np.ptp(labels, axis=0) > 0
    names = (*DISEASES, "Mean AUC")
    aucs, losses, rows, comparisons = {}, {}, [], []
    for key, logits in data.items():
        if not key.startswith("logits_"):
            continue
        condition = key[7:]
        logits = logits[..., None] if logits.ndim == 2 else logits
        scores = np.empty((len(counts), len(names)))
        for i in range(len(DISEASES)):
            scores[:, i] = np.mean([weighted_auc(labels[:, i], z, counts) for z in logits[:, i].T], axis=0)
        scores[:, -1] = scores[:, :-1][:, eligible].mean(1) if eligible.any() else np.nan
        aucs[condition] = scores
        losses[condition] = bce(logits, labels[..., None]).mean(axis=-1)
    full = aucs["full"]
    full_loss = losses["full"]
    for condition, scores in aucs.items():
        delta = scores - full
        loss = losses[condition]
        class_bce = np.r_[loss.mean(0), loss.mean()]
        class_bce_delta = np.r_[(loss - full_loss).mean(0), (loss - full_loss).mean()]
        for i, disease in enumerate(names):
            low, high, valid = interval(scores[1:, i])
            drop_low, drop_high, _ = interval(-delta[1:, i])
            rows.append(dict(condition=condition, disease=disease,
                             auc=float(scores[0, i]) if np.isfinite(scores[0, i]) else None,
                             auc_ci_low=low, auc_ci_high=high, bootstrap_valid=valid,
                             delta_vs_full=float(delta[0, i]) if valid else None,
                             auc_drop_vs_full=float(-delta[0, i]) if valid else None,
                             auc_drop_ci_low=drop_low, auc_drop_ci_high=drop_high,
                             mean_bce=float(class_bce[i]), bce_increment=float(class_bce_delta[i])))
    for a, b in itertools.combinations(aucs, 2):
        delta = aucs[a] - aucs[b]
        for i, disease in enumerate(names):
            low, high, valid = interval(delta[1:, i])
            comparisons.append(dict(condition_a=a, condition_b=b, disease=disease,
                                    auc_a_minus_b=float(delta[0, i]) if valid else None,
                                    ci_low=low, ci_high=high, bootstrap_valid=valid))
    return rows, comparisons


def axis_audit(labels, data, auc):
    table = {(row["condition"], row["disease"]): row for row in auc}
    conditions = ("remove_specific_ax", "remove_specific_recomputed_gate_ax",
                  "remove_all_fixed_gate_ax", "remove_all_ax")
    rows = []
    fixed = data["logits_remove_specific_ax"]
    full_fixed = data["logits_remove_all_fixed_gate_ax"]
    full_recomputed = data["logits_remove_all_ax"]
    for i, disease in enumerate(DISEASES):
        for group in GROUPS:
            selected = group_mask(labels[:, i], group)
            if not selected.any():
                continue
            rows.append(dict(disease=disease, group=group, n=int(selected.sum()),
                             shared_feature_l2=float(data["fusion_drift"][selected, 0].mean()),
                             native_base_abs_logit_change=float(data["base_drift"][selected, i, 0].mean()),
                             prototype_query_max_l2=float(data["prototype_drift"][selected, i, 0].max()),
                             retained_gate_max_abs_change=float(data["retained_gate_drift"][selected, i, 0].max()),
                             add_shared_removal_mean_logit_change=float((full_fixed - fixed)[selected, i].mean()),
                             recompute_gate_mean_abs_logit_change=float(abs(full_recomputed - full_fixed)[selected, i].mean())))
    return rows, [table[condition, disease] for condition in conditions for disease in (*DISEASES, "Mean AUC")]


def panel(args, labels, data, clinical):
    rng = np.random.default_rng(args.seed)
    matrices, contrasts, association, clinical_results = [], [], {}, {}
    for i, disease in enumerate(DISEASES):
        association[disease] = {}
        for group in GROUPS:
            selected = group_mask(labels[:, i], group)
            weights = data["weight"][selected, i]
            correlations = {}
            association[disease][group] = correlations
            if len(weights):
                correlations["gate_distribution"] = dict(n=len(weights),
                    per_weight_near_zero=proportion(weights <= args.saturation),
                    per_weight_near_one=proportion(weights >= 1 - args.saturation),
                    patient_near_equal=proportion(np.ptp(weights, axis=1) <= args.weight_gap))
                full_bce = bce(data["final"][selected, i], labels[selected, i])
                shared_bce = bce(data["logits_shared_only"][selected, i], labels[selected, i])
                difference = shared_bce - full_bce
                correlations["specific_branch_vs_shared_only"] = dict(
                    improved=proportion(difference > 0), harmed=proportion(difference < 0),
                    unchanged=proportion(difference == 0), mean_bce_improvement=float(difference.mean()))
            for key in (*METRICS, "forced_equal_gate_contribution", "ungated_minus_specific"):
                values = (data["ungated"] - data["specific"] if key == "ungated_minus_specific" else data[key])[selected, i]
                matrices.extend(dict(metric=key, disease=disease, group=group, view=v,
                                     **stats(values[:, j], args.bootstrap, rng))
                                for j, v in enumerate(PLANES))
                for a, b in itertools.combinations(range(3), 2):
                    contrasts.append(dict(metric=key, group=group, comparison="within_disease",
                                          disease_a=disease, disease_b=disease, view_a=PLANES[a], view_b=PLANES[b],
                                          **stats(values[:, a] - values[:, b], args.bootstrap, rng)))
                if key in (*METRICS[:-1], "forced_equal_gate_contribution") and len(weights):
                    correlations[key] = gate_association(values, weights, args)
                if group == "positive" and disease in clinical and key in ("all", "specific", "ungated", "weight"):
                    clinical_results.setdefault(disease, {})[key] = (
                        clinical_agreement(clinical[disease], values.mean(0)) if len(values) else None)
    # Compare disease-specific view profiles on the same patients using view contrasts.
    for key in METRICS:
        for i, j in itertools.combinations(range(len(DISEASES)), 2):
            first, second = data[key][:, i], data[key][:, j]
            for a, b in itertools.combinations(range(3), 2):
                delta = (first[:, a] - first[:, b]) - (second[:, a] - second[:, b])
                contrasts.append(dict(metric=key, group="all", comparison="between_diseases",
                                      disease_a=DISEASES[i], disease_b=DISEASES[j],
                                      view_a=PLANES[a], view_b=PLANES[b], **stats(delta, args.bootstrap, rng)))
    return matrices, contrasts, association, clinical_results


def bce(logits, labels):
    return np.logaddexp(0, logits) - logits * labels


def plots(output, data, auc):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=155)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, key in zip(axes.flat, METRICS[:-1]):
        matrix = data[key].mean(0)
        limit = max(abs(matrix).max(), 1e-8)
        plot = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(xticks=range(3), xticklabels=VIEWS, yticks=range(len(DISEASES)), yticklabels=DISEASES,
               title=key.replace("_", " ").title())
        fig.colorbar(plot, ax=ax, label="BCE contribution")
    save(fig, "contribution_heatmaps")
    fig, ax = plt.subplots(figsize=(5, 4))
    plot = ax.imshow(data["weight"].mean(0), cmap="viridis", vmin=0, vmax=1)
    ax.set(xticks=range(3), xticklabels=VIEWS, yticks=range(len(DISEASES)), yticklabels=DISEASES,
           title="Mean independent gate")
    fig.colorbar(plot, ax=ax)
    save(fig, "weight_heatmap")

    fig, axes = plt.subplots(len(DISEASES), 2, figsize=(9, 8))
    for i, disease in enumerate(DISEASES):
        axes[i, 0].bar(VIEWS, data["specific"][:, i].mean(0))
        axes[i, 1].bar(VIEWS, data["weight"][:, i].mean(0))
        axes[i, 0].set_ylabel(disease)
        axes[i, 1].set_ylim(0, 1)
    axes[0, 0].set_title("Mean specific BCE contribution")
    axes[0, 1].set_title("Mean sigmoid gate")
    save(fig, "contribution_vs_weight_bars")

    fig, axes = plt.subplots(len(DISEASES), 2, figsize=(9, 8))
    for i, disease in enumerate(DISEASES):
        for j, key in enumerate(("specific", "weight")):
            axes[i, j].boxplot(data[key][:, i])
            axes[i, j].set(xticks=(1, 2, 3), xticklabels=VIEWS, ylabel=disease)
    axes[0, 0].set_title("Specific BCE contribution")
    axes[0, 1].set_title("Gate weight")
    save(fig, "patient_distributions")

    fig, axes = plt.subplots(1, len(DISEASES), figsize=(13, 4), sharex=True)
    for i, ax in enumerate(axes):
        for j, view in enumerate(VIEWS):
            ax.scatter(data["weight"][:, i, j], data["specific"][:, i, j], s=8, alpha=.42, label=view)
        ax.set(title=DISEASES[i], xlabel="Gate weight")
    axes[0].set_ylabel("Specific BCE contribution")
    axes[-1].legend()
    save(fig, "contribution_weight_scatter")

    fig, axes = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={"width_ratios": (1, 1.35)})
    mean = [row for row in auc if row["disease"] == "Mean AUC" and row["auc"] is not None]
    ax = axes[0]
    ax.barh([row["condition"] for row in mean], [row["auc"] for row in mean])
    ax.set(xlim=(0, 1), xlabel="Mean AUC")
    ax.invert_yaxis()
    conditions = [row["condition"] for row in mean]
    deltas = {(row["condition"], row["disease"]): row["delta_vs_full"] for row in auc}
    if conditions:
        matrix = np.asarray([[deltas.get((condition, disease)) for disease in DISEASES]
                             for condition in conditions], dtype=float)
        limit = max(np.nanmax(abs(matrix)), 1e-8)
        plot = axes[1].imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        axes[1].set(xticks=range(len(DISEASES)), xticklabels=DISEASES, yticks=[],
                    title="Disease AUC change from full")
        fig.colorbar(plot, ax=axes[1], shrink=.75)
    save(fig, "auc_interventions")


def positive_heatmap(output, labels, data):
    metrics = ("all", "specific", "forced_equal_gate_contribution", "shapley", "weight")
    titles = ("Full view", "Specific view", "Fixed gate = 1", "Shapley", "Native weight")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout="constrained")
    for ax, key, title in zip(axes.flat, metrics, titles):
        matrix = np.stack([data[key][labels[:, i] == 1, i].mean(0) if labels[:, i].any()
                           else np.full(len(PLANES), np.nan) for i in range(len(DISEASES))])
        finite = matrix[np.isfinite(matrix)]
        bound = max(np.abs(finite).max(), 1e-8) if len(finite) else 1
        image = ax.imshow(matrix, cmap="viridis" if key == "weight" else "RdBu_r",
                          vmin=0 if key == "weight" else -bound, vmax=1 if key == "weight" else bound)
        ax.set(xticks=range(3), xticklabels=VIEWS, yticks=range(len(DISEASES)), yticklabels=DISEASES,
               title=title)
        for i, j in np.ndindex(matrix.shape):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.3f}" if np.isfinite(value) else "N/A",
                    ha="center", va="center", color="white" if abs(value) > bound * .6 else "black")
        fig.colorbar(image, ax=ax, shrink=.75)
    axes.flat[-1].set_visible(False)
    fig.savefig(output / "positive_disease_view_heatmaps.png", dpi=160)
    plt.close(fig)


def selection_and_decomposition(output, labels, data, gap):
    frequencies = []
    weights = data["weight"]
    for i, disease in enumerate(DISEASES):
        for group in GROUPS:
            selected = weights[group_mask(labels[:, i], group), i]
            for extreme, sign in (("highest", 1), ("lowest", -1)):
                signed = selected * sign
                distance = signed.max(1, keepdims=True) - signed
                exact = distance == 0
                exact_tie = exact.sum(1) > 1
                near = distance <= gap
                near_nonexact = (near.sum(1) > 1) & ~exact_tie
                unique_separated = near.sum(1) == 1
                for j, view in enumerate(PLANES):
                    frequencies.append(dict(
                        disease=disease, group=group, extreme=extreme, view=view, n=len(selected),
                        exact_unique_count=int((exact[:, j] & ~exact_tie).sum()),
                        exact_unique_frequency=proportion(exact[:, j] & ~exact_tie),
                        separated_winner_count=int((exact[:, j] & unique_separated).sum()),
                        separated_winner_frequency=proportion(exact[:, j] & unique_separated),
                        exact_tie_member_count=int((exact[:, j] & exact_tie).sum()),
                        near_nonexact_member_count=int((near[:, j] & near_nonexact).sum()),
                        exact_tie_patients=int(exact_tie.sum()),
                        near_nonexact_patients=int(near_nonexact.sum()),
                        all_exactly_equal=int((exact.sum(1) == len(PLANES)).sum()),
                        all_near_equal=int((near.sum(1) == len(PLANES)).sum())))
    write_csv(output / "view_selection_frequencies.csv", frequencies)

    components, profiles, scales = [], [], []
    metrics = ("weight", "all", "specific", "ungated", "forced_equal_gate_contribution", "shapley")
    for metric in metrics:
        x = data[metric].astype(float)
        centered = x - x.mean(axis=2, keepdims=True)
        native_rms = np.sqrt(np.mean(centered**2, axis=(0, 2)))
        for disease, scale in zip(DISEASES, native_rms):
            scales.append(dict(metric=metric, disease=disease, centered_rms=float(scale),
                               scale_defined=bool(scale > 0)))
        for scaling in (("native",) if metric == "weight" else ("native", "disease_rms")):
            z = centered
            if scaling == "disease_rms":
                divisor = native_rms[None, :, None]
                z = np.divide(z, divisor, out=np.zeros_like(z), where=divisor > 0)
            common = z.mean(axis=(0, 1), keepdims=True)
            disease_mean = z.mean(axis=0, keepdims=True)
            disease_specific = disease_mean - common
            patient = z - disease_mean
            total = np.mean(z**2)
            variances = [np.mean(component**2) for component in (common, disease_specific, patient)]
            np.testing.assert_allclose(sum(variances), total, atol=1e-12)
            for name, variance, component in zip(
                ("common_view", "disease_specific", "patient_adaptive"),
                variances, (common, disease_specific, patient)
            ):
                components.append(dict(metric=metric, scaling=scaling, component=name,
                                       rms=float(np.sqrt(variance)), variance=float(variance),
                                       variance_fraction=float(variance / total) if total else None,
                                       mean_view_range=float(np.ptp(component, axis=-1).mean())))
            for i, disease in enumerate(DISEASES):
                for j, view in enumerate(PLANES):
                    profiles.append(dict(metric=metric, scaling=scaling, disease=disease, view=view,
                                         common_view=common[0, 0, j],
                                         disease_specific=disease_specific[0, i, j],
                                         patient_sd=patient[:, i, j].std()))
    write_csv(output / "view_variance_decomposition.csv", components)
    write_csv(output / "view_decomposition_profiles.csv", profiles)
    write_csv(output / "view_decomposition_scales.csv", scales)

    fig, axes = plt.subplots(2, 3, figsize=(14, 6), layout="constrained")
    for i, extreme in enumerate(("highest", "lowest")):
        for j, group in enumerate(GROUPS):
            ax = axes[i, j]
            rows = [row for row in frequencies if row["extreme"] == extreme and row["group"] == group]
            matrix = np.array([row["separated_winner_frequency"] for row in rows], dtype=float).reshape(3, 3)
            image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
            ax.set(xticks=range(3), xticklabels=VIEWS, yticks=range(3), yticklabels=DISEASES,
                   title=f"{extreme.capitalize()} | {group}")
    fig.colorbar(image, ax=axes, label="Frequency of separated winner", shrink=.8)
    fig.savefig(output / "view_selection_frequencies.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    left = np.zeros(len(metrics))
    for component in ("common_view", "disease_specific", "patient_adaptive"):
        values = [row["variance_fraction"] or 0 for row in components
                  if row["component"] == component
                  and row["scaling"] == ("native" if row["metric"] == "weight" else "disease_rms")]
        ax.barh(range(len(metrics)), values, left=left, label=component.replace("_", " "))
        left += values
    ax.set(yticks=range(len(metrics)), yticklabels=metrics, xlabel="Fraction of across-view variation",
           xlim=(0, 1))
    ax.invert_yaxis()
    ax.legend()
    fig.savefig(output / "view_variance_decomposition.png", dpi=150)
    plt.close(fig)
    return components


def checkpoint_path(path):
    return path / "best.pt" if path.is_dir() else path


def find_ungated(checkpoint, metadata):
    markers = ("ones", "equal", "ungated", "no_gate")
    candidates = [p for p in checkpoint.parent.parent.glob("*/best.pt") if p != checkpoint]
    candidates.sort(key=lambda p: (not any(x in p.parent.name.lower() for x in markers), str(p)))
    for path in candidates:
        saved = load(path)
        if (saved.get("gate_mode") == "ones" and saved.get("experiment") == metadata["experiment"]
                and saved.get("fusion") == metadata.get("fusion")
                and tuple(saved.get("classes", ())) == DISEASES
                and saved.get("stage1_sha256") == metadata.get("stage1_sha256")):
            return path
    return None


def analyze(args, name, checkpoint, stage1, records, train_records, clinical, reference=None):
    output = args.output / name
    output.mkdir(parents=True, exist_ok=False)
    if args.feature_cache:
        ids, labels, data, epoch, fusion, gate = replay(args, records, checkpoint, stage1)
    else:
        ids, labels, data, epoch, fusion, gate = collect(args, records, checkpoint, stage1)
    backbone, model, size, _ = build(checkpoint, stage1, args.device)
    training_rank, ranking_info = training_gate_order(args, checkpoint, train_records, model, backbone, size)
    del backbone
    gate_controls(args, data, model, training_rank)
    del model
    data["forced_equal_gate_contribution"] = data["ungated"].copy()
    saved = load(checkpoint)
    reference = reference or find_ungated(checkpoint, saved)
    mode = "trained_equal_gate" if gate == "ones" else "forced_equal_gate"
    if reference:
        reference_meta = load(reference)
        if reference_meta.get("gate_mode") != "ones":
            raise ValueError(f"{reference}: independent reference must have trained gate_mode=ones")
        # Embedded reference weights may originate from a different Stage 1.
        reference_stage1 = args.ungated_stage1_checkpoint or (
            stage1 if reference_meta.get("stage1_sha256") == saved.get("stage1_sha256") else None)
        other_ids, other_labels, other, _, _, _ = collect(args, records, reference, reference_stage1)
        np.testing.assert_array_equal(ids, other_ids)
        np.testing.assert_array_equal(labels, other_labels)
        data["ungated"] = other["specific"]
        data["logits_trained_equal_reference"] = other["logits_full"]
        mode = "trained_equal_gate"
    rows, patient_correlations = [], []
    for n, patient in enumerate(ids):
        for i, disease in enumerate(DISEASES):
            row = dict(patient=patient, disease=disease, label=int(labels[n, i]), ungated_source=mode,
                       base_logit=data["base"][n, i], specific_residual_logit=data["specific_residual"][n, i],
                       final_logit=data["final"][n, i])
            for j, view in enumerate(PLANES):
                for key in METRICS:
                    row[f"{key}_{view}"] = data[key][n, i, j]
                row[f"forced_equal_{view}"] = data["forced_equal_gate_contribution"][n, i, j]
            rows.append(row)
            weights = data["weight"][n, i]
            for key in (*METRICS[:-1], "forced_equal_gate_contribution"):
                values = data[key][n, i]
                spearman, kendall = correlation(values, weights)
                patient_correlations.append(dict(
                    patient=patient, disease=disease, label=int(labels[n, i]), metric=key,
                    spearman=spearman, kendall=kendall, weight_all_equal=not np.ptp(weights),
                    contribution_all_equal=not np.ptp(values),
                    weight_max_tied=int((weights == weights.max()).sum()) > 1,
                    contribution_max_tied=int((values == values.max()).sum()) > 1))
    write_csv(output / "patient_contributions.csv", rows)
    write_csv(output / "patient_correlations.csv", patient_correlations)
    np.savez_compressed(output / "features_and_interventions.npz", patient_ids=ids, labels=labels, classes=DISEASES,
                        planes=PLANES, coalitions=["".join(VIEWS[i] for i in group) for group in COALITIONS],
                        **data)
    matrices, contrasts, association, clinical_results = panel(args, labels, data, clinical)
    write_csv(output / "disease_view_statistics.csv", matrices)
    write_csv(output / "view_contrasts.csv", contrasts)
    auc, auc_pairs = classify_report(args, labels, data)
    write_csv(output / "classification_auc.csv", auc)
    write_csv(output / "paired_auc_comparisons.csv", auc_pairs)
    selection_and_decomposition(output, labels, data, args.weight_gap)
    summary = {(r["metric"], r["disease"], r["group"], r["view"]): r["mean"] for r in matrices}
    by_auc = {(r["condition"], r["disease"]): r for r in auc}
    matrix_rows = []
    for disease in DISEASES:
        for group in GROUPS:
            for view in PLANES:
                row = dict(disease=disease, group=group, view=view)
                for key in (*METRICS, "forced_equal_gate_contribution"):
                    row[f"mean_{key}"] = summary[(key, disease, group, view)]
                # AUC requires both classes, so a single-class subgroup has no AUC.
                for kind in ("all", "specific"):
                    outcome = by_auc[(f"remove_{kind}_{view}", disease)]
                    for field in ("auc", "auc_drop_vs_full", "auc_drop_ci_low", "auc_drop_ci_high"):
                        row[f"{kind}_{field}"] = outcome[field] if group == "all" else None
                matrix_rows.append(row)
    write_csv(output / "disease_view_contribution_and_auc.csv", matrix_rows)
    write_csv(output / "shared_specific_final_auc.csv",
              [row for row in auc if row["condition"] in ("shared_only", "specific_only", "full")])
    audit, audit_auc = axis_audit(labels, data, auc)
    write_csv(output / "axial_mask_audit.csv", audit)
    write_csv(output / "axial_mask_auc.csv", audit_auc)
    write_json(output / "association_and_clinical.json", dict(
        checkpoint=str(checkpoint), epoch=epoch, split=args.split, patients=len(ids), fusion=fusion, gate=gate,
        ungated_source=mode, reference_checkpoint=str(reference) if reference else None,
        bootstrap=dict(repeats=args.bootstrap, unit="patient", confidence_level=.95,
                       random_control_repeats=args.random_repeats,
                       random_auc="Mean of repeat-specific AUCs on each paired resample",
                       disease_shuffle="Random non-identity disease permutation per patient and repeat; fixed ACL/Meniscus swap reported separately"),
        training_view_rank=ranking_info,
        decomposition=dict(
            centering="Subtract the three-view mean separately for each patient-disease pair.",
            common_view="Mean centered view profile across all patients and diseases.",
            disease_specific="Mean centered view profile across patients for that disease minus common profile.",
            patient_adaptive="Centered patient-disease profile minus that disease's mean profile.",
            variance="Mean squared component over patients, diseases and views divided by total centered mean square.",
            scaling="For cross-disease contribution comparisons, divide each disease's centered values by its RMS across patients and views. Zero RMS profiles remain zero. Native signed BCE is retained in other reports.",
            interpretation="Patient-adaptive variance measures patient-level variation of the view profile, without attributing that variation to improved predictions."),
        thresholds=dict(contribution_gap=args.contribution_gap, weight_gap=args.weight_gap, saturation=args.saturation),
        clinical_preference=clinical, clinical_agreement=clinical_results, association=association,
        interpretation=dict(
            full_view="Zero shared feature before fusion and projected specific Value; recompute native gates and base.",
            specific_view="Keep shared features, base logits and native gates; zero projected specific Value.",
            shared_only=("Native learned base head." if fusion == "residual" else
                         "Original classifier evaluated with all specific Values zero."),
            specific_only="Zero shared contribution and use original classifier biases and full native gates.",
            residual_logit=("Final minus native base logits." if fusion == "residual" else
                            "Final minus the original classifier evaluated with all specific Values zero."),
            base_logit=("Native backbone classifier output; for label-free shared_concat the head is unsupervised."
                        if fusion == "shared_concat" else "Native backbone classifier output."),
            auc_gate_ties="Highest and lowest gate AUC use first view in ax, cor, sag order for ties; association excludes tied extremes.",
            axial_audit="Compare specific removal, additional shared removal at fixed gates, and re-computed gates. Shared-concat appends the new fused shared vector directly; its backbone base logit is not added.",
            caveat="Interventions measure sensitivity to feature masking; masked inputs may be out of distribution. Labels are used only for evaluation.")))
    plots(output, data, auc)
    positive_heatmap(output, labels, data)
    return auc, matrices, dict(experiment=name, checkpoint=str(checkpoint), ungated_source=mode, patients=len(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Stage 2 checkpoint file or run directory")
    parser.add_argument("--stage1-checkpoint", type=Path, help="Required when Stage 2 does not embed the backbone")
    parser.add_argument("--experiment", help="Output name for a single experiment")
    parser.add_argument("--manifest", type=Path, help="JSON list of experiment objects with name, checkpoint and optional stage1_checkpoint/ungated_checkpoint")
    parser.add_argument("--feature-cache", type=Path, help="Replay an existing features_and_interventions.npz for a single checkpoint")
    parser.add_argument("--training-gates", type=Path, help="Optional existing train-split gate archive instead of fresh checkpoint inference")
    parser.add_argument("--ungated-checkpoint", type=Path, help="Independently trained gate_mode=ones checkpoint")
    parser.add_argument("--ungated-stage1-checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--clinical-preferences", type=Path, help="JSON mapping diseases to ordered view tiers, best first")
    parser.add_argument("--include-abnormal-clinical", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("view_contribution_analysis"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--random-repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight-gap", type=float, default=.05)
    parser.add_argument("--contribution-gap", type=float, default=.10)
    parser.add_argument("--saturation", type=float, default=.05)
    args = parser.parse_args()
    if bool(args.manifest) == bool(args.checkpoint):
        parser.error("provide either --checkpoint or --manifest")
    if (args.feature_cache or args.training_gates) and args.manifest:
        parser.error("--feature-cache and --training-gates require a single --checkpoint")
    if (min(args.batch_size, args.bootstrap, args.torch_threads, args.random_repeats) < 1 or args.workers < 0
            or not 0 <= args.weight_gap <= 1 or not 0 <= args.saturation <= .5
            or not math.isfinite(args.contribution_gap) or args.contribution_gap < 0):
        parser.error("invalid batch, bootstrap, thread count or threshold")
    torch.set_num_threads(args.torch_threads)
    train, test = split_records(read_records(args.metadata or args.data_root / "MRNet_Multilabel_Metadata.xlsx"))
    records = train if args.split == "train" else test
    clinical = clinical_config(args.clinical_preferences, args.include_abnormal_clinical)
    if args.checkpoint:
        checkpoint = checkpoint_path(args.checkpoint)
        entries = [(args.experiment or checkpoint.parent.name, checkpoint, args.stage1_checkpoint,
                    checkpoint_path(args.ungated_checkpoint) if args.ungated_checkpoint else None)]
    else:
        folder = args.manifest.parent
        entries = [(item["name"], checkpoint_path(folder / item["checkpoint"]),
                    folder / item["stage1_checkpoint"] if item.get("stage1_checkpoint") else args.stage1_checkpoint,
                    checkpoint_path(folder / item["ungated_checkpoint"]) if item.get("ungated_checkpoint") else None)
                   for item in json.loads(args.manifest.read_text(encoding="utf-8"))]
    names = [entry[0] for entry in entries]
    if not names or len(set(names)) != len(names) or any(
        not name or name in (".", "..") or any(c in name for c in "/\\:") for name in names
    ):
        parser.error("experiment names must be unique directory names")
    args.output.mkdir(parents=True, exist_ok=True)
    auc_comparison, matrix_comparison, runs = [], [], []
    for name, checkpoint, stage1, reference in entries:
        auc, matrices, run = analyze(args, name, checkpoint, stage1, records, train, clinical, reference)
        auc_comparison.extend(dict(experiment=name, **row) for row in auc)
        matrix_comparison.extend(dict(experiment=name, **row) for row in matrices)
        runs.append(run)
    if len(entries) > 1:
        write_csv(args.output / "cross_experiment_auc.csv", auc_comparison)
        write_csv(args.output / "cross_experiment_view_statistics.csv", matrix_comparison)
        write_json(args.output / "cross_experiment_runs.json", runs)


if __name__ == "__main__":
    main()
