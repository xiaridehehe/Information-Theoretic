"""Prototype-guided Stage 2 classification without labels at inference."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Stage2Model(nn.Module):
    def __init__(self, classes, shared_dim, specific_dim, prototype_samples=5, eps=1e-8,
                 classification="residual", gate_mode="dot"):
        self.classification = classification
        self.gate_mode = gate_mode
        super().__init__()
        self.prototype_samples = prototype_samples
        self.eps = eps
        self.register_buffer("class_ids", torch.eye(classes))
        self.register_buffer("anchors", torch.zeros(classes, shared_dim))
        self.register_buffer("shared_mean", torch.zeros(shared_dim))
        self.mean_encoder = nn.Sequential(nn.Linear(classes, shared_dim), nn.ReLU(),
                                          nn.Linear(shared_dim, shared_dim))
        self.std_encoder = nn.Sequential(nn.Linear(classes, shared_dim), nn.ReLU(),
                                         nn.Linear(shared_dim, shared_dim))
        self.query = nn.Linear(shared_dim, shared_dim)
        self.key = nn.Linear(specific_dim, shared_dim)
        self.value = nn.Linear(specific_dim, shared_dim)
        input_dim = (4 if classification == "shared_concat" else 3) * shared_dim
        self.heads = nn.ModuleList(nn.Linear(input_dim, 1) for _ in range(classes))
        if gate_mode == "ones":
            self.query.requires_grad_(False)
            self.key.requires_grad_(False)
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, shared, specific, base_logits):
        mu = self.mean_encoder(self.class_ids)
        sigma = F.softplus(self.std_encoder(self.class_ids)) + self.eps
        prototypes = mu
        if self.training:
            noise = torch.randn_like(mu.expand(self.prototype_samples, -1, -1))
            prototypes = (mu + sigma * noise).mean(dim=0)
        logits, gates = self.classify(shared, specific, base_logits, prototypes)
        scores = (F.normalize(shared - self.shared_mean, dim=-1, eps=self.eps)
                  @ F.normalize(prototypes, dim=-1, eps=self.eps).T)
        return dict(logits=logits, gates=gates, mu=mu, sigma=sigma, scores=scores)

    def classify(self, shared, specific, base_logits, prototypes):
        classes, dim = prototypes.shape[-2:]
        if self.gate_mode == "ones":
            gates = specific.new_ones((specific.shape[0], classes, specific.shape[1]))
        else:
            query, key = self.query(prototypes), self.key(specific)
            if self.gate_mode == "cosine":
                query = F.normalize(query, dim=-1, eps=self.eps)
                key = F.normalize(key, dim=-1, eps=self.eps)
                association = 2.0 * (query @ key.transpose(1, 2))
            else:
                association = query @ key.transpose(1, 2) / math.sqrt(dim)
            gates = association.sigmoid()
            if self.gate_mode == "sigmoid_softmax":
                gates = gates.softmax(dim=-1)
        fused = (gates[..., None] * self.value(specific)[:, None]).flatten(start_dim=2)
        if self.classification == "shared_concat":
            fused = torch.cat((fused, shared[:, None].expand(-1, classes, -1)), dim=-1)
        logits = torch.cat([head(fused[:, i]) for i, head in enumerate(self.heads)], dim=1)
        if self.classification == "residual":
            logits = base_logits + logits
        return logits, gates


@torch.no_grad()
def fit_anchors(model, shared, labels, gamma):
    shared, labels = shared.double(), labels.double()
    mean = shared.mean(dim=0)
    centered_labels = labels - labels.mean(dim=0)
    gram = centered_labels.T @ centered_labels
    gram.diagonal().add_(gamma)
    anchors = torch.linalg.solve(gram, centered_labels.T @ (shared - mean))
    model.anchors.copy_(anchors)
    model.shared_mean.copy_(mean)


LOSS_WEIGHTS = {"classification": "lambda_cls", "semantic_anchor": "lambda_anchor", "ranking": "lambda_rank"}


def stage2_losses(model, output, labels, config):
    margins = output["scores"][:, :, None] - output["scores"][:, None, :]
    pairs = (labels[:, :, None] == 1) & (labels[:, None, :] == 0)
    threshold = config["ranking_margin"]
    pair_count = pairs.sum()
    satisfied = ((margins >= threshold) & pairs).sum()
    zero = labels.new_zeros(())
    raw = dict.fromkeys(LOSS_WEIGHTS, zero)
    if config["lambda_cls"]:
        raw["classification"] = F.binary_cross_entropy_with_logits(output["logits"], labels)
    if config["lambda_anchor"]:
        valid = model.anchors.norm(dim=-1) > model.eps
        distance = 1 - F.cosine_similarity(output["mu"], model.anchors, dim=-1, eps=model.eps)
        raw["semantic_anchor"] = distance.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
    if config["lambda_rank"]:
        violations = (threshold - margins).relu().masked_fill(~pairs, 0)
        raw["ranking"] = violations.sum() / pair_count.clamp_min(1)
    weighted = {key: value * config[LOSS_WEIGHTS[key]] for key, value in raw.items()}
    return sum(weighted.values()), raw, weighted, pair_count, satisfied


@torch.no_grad()
def frozen_features(stage1, slices, counts, planes):
    """The old residual head is evaluated only to collect comparison logits."""
    output = stage1(slices, counts)
    return (output["global_shared"], torch.stack([output["specific"][plane] for plane in planes], dim=1),
            output["base_logits"], output["final_logits"])
