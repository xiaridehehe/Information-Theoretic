"""Relation-aware Stage 2 prototypes and discrimination."""

import torch
from torch import nn
from torch.nn import functional as F

from stage2 import Stage2Model, stage2_losses


@torch.no_grad()
def positive_phi(labels):
    centered = labels.double() - labels.double().mean(dim=0)
    unit = F.normalize(centered, dim=0)
    relation = (unit.T @ unit).clamp(0, 1)
    relation.fill_diagonal_(0)
    return relation


class RelationStage2Model(Stage2Model):
    def __init__(self, classes, shared_dim, specific_dim, *, config, gate_mode,
                 classification="residual"):
        if gate_mode not in ("dot", "cosine"):
            raise ValueError("Relation-aware prototypes require independent sigmoid view gates")
        super().__init__(classes, shared_dim, specific_dim, config["prototype_samples"],
                         config["eps"], classification=classification, gate_mode=gate_mode)
        self.config = config
        self.register_buffer("global_relation", torch.zeros(classes, classes))
        self.relation_logits = nn.Parameter(torch.zeros(classes, classes))
        self.relation_projection = nn.Linear(shared_dim, shared_dim, bias=False)
        self.delta_mean = nn.Linear(shared_dim, shared_dim, bias=False)
        self.delta_log_std = nn.Linear(shared_dim, shared_dim, bias=False)
        if not config["relation_enabled"]:
            for parameter in (self.relation_logits, *self.relation_projection.parameters(),
                              *self.delta_mean.parameters(), *self.delta_log_std.parameters()):
                parameter.requires_grad_(False)
        else:
            self.relation_logits.requires_grad_(config["relation_gate_enabled"])
            self.delta_mean.requires_grad_(config["relation_alpha"] > 0)
            self.delta_log_std.requires_grad_(config["relation_beta"] > 0)

    def forward(self, shared, specific, base_logits):
        config = self.config
        batch, classes = base_logits.shape
        if not config["relation_enabled"]:
            output = super().forward(shared, specific, base_logits)
            return dict(output, dynamic_mu=output["mu"].expand(batch, -1, -1),
                        dynamic_sigma=output["sigma"].expand(batch, -1, -1),
                        relation=shared.new_zeros(batch, classes, classes))

        mu = self.mean_encoder(self.class_ids)
        sigma = F.softplus(self.std_encoder(self.class_ids)) + self.eps
        relation = self.global_relation
        if config["relation_gate_enabled"]:
            relation = relation * self.relation_logits.sigmoid()
        relation = relation.expand(batch, -1, -1)
        if config["patient_evidence_enabled"]:
            evidence = base_logits.sigmoid()
            if config["detach_patient_evidence"]:
                evidence = evidence.detach()
            relation = relation * evidence[:, None, :]
        relation = relation / relation.sum(dim=-1, keepdim=True).clamp_min(1)

        semantic = relation @ self.relation_projection(mu)
        dynamic_mu = mu + config["relation_alpha"] * self.delta_mean(semantic)
        dynamic_sigma = sigma * torch.exp(config["relation_beta"] * self.delta_log_std(semantic).tanh())
        prototypes = dynamic_mu
        if self.training:
            noise = torch.randn_like(dynamic_mu.expand(self.prototype_samples, -1, -1, -1))
            prototypes = (dynamic_mu + dynamic_sigma * noise).mean(dim=0)
        logits, gates = self.classify(shared, specific, base_logits, prototypes)
        scores = F.cosine_similarity((shared - self.shared_mean)[:, None], prototypes,
                                     dim=-1, eps=self.eps)
        return dict(logits=logits, gates=gates, mu=mu, sigma=sigma, scores=scores,
                    dynamic_mu=dynamic_mu, dynamic_sigma=dynamic_sigma, relation=relation)


def prototype_discrimination(dynamic_mu, anchors, margin, eps):
    valid = anchors.norm(dim=-1) > eps
    pairs = valid[:, None] & valid[None, :]
    pairs.fill_diagonal_(False)
    unit_anchors = F.normalize(anchors, dim=-1, eps=eps)
    alignment = F.normalize(dynamic_mu, dim=-1, eps=eps) @ unit_anchors.T
    margins = margin * (1 - (unit_anchors @ unit_anchors.T).clamp(-1, 1)) / 2
    own_alignment = alignment.diagonal(dim1=-2, dim2=-1)
    violations = (margins - own_alignment[..., None] + alignment).relu()
    return violations.masked_fill(~pairs, 0).sum() / (len(dynamic_mu) * pairs.sum()).clamp_min(1)


def relation_stage2_losses(model, output, labels, base_logits, config):
    total, raw, weighted, pairs, satisfied = stage2_losses(model, output, labels, config)
    additions = {
        "base": (config["lambda_base"], lambda: F.binary_cross_entropy_with_logits(base_logits, labels)),
        "prototype_discrimination": (
            config["lambda_dis"] if config["prototype_discrimination_enabled"] else 0,
            lambda: prototype_discrimination(output["dynamic_mu"], model.anchors,
                                             config["prototype_margin"], model.eps)),
    }
    for key, (weight, compute) in additions.items():
        raw[key] = compute() if weight else labels.new_zeros(())
        weighted[key] = weight * raw[key]
        total = total + weighted[key]
    return total, raw, weighted, pairs, satisfied
