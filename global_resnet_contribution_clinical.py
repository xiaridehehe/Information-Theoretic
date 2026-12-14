"""Clinical-prior prototype variants for the Global-ResNet E5 no-mask experiment."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from data.mrnet_multilabel import LABEL_NAMES
from stage2_contribution import ContributionStage2
from train_stage2 import PLANES as STAGE2_PLANES

MODES = ("baseline", "A1_anchor_target_global", "A2_anchor_target_adaptive",
         "B1_feature_target_global", "B2_feature_target_adaptive",
         "C1_anchor_fusion_global", "C2_anchor_fusion_adaptive",
         "D1_feature_fusion_global", "D2_feature_fusion_adaptive")
VIEWS = ("ax", "cor", "sag")
ORDER = tuple(STAGE2_PLANES.index(v) for v in VIEWS)


def allocate(weights, dim):
    if (dim < 3 or len(weights) != 3 or any(not math.isfinite(x) or x < 0 for x in weights)
            or sum(weights) <= 0):
        raise ValueError("Expected three finite nonnegative preferences with positive sum and D >= 3")
    quotas = [dim * w / sum(weights) for w in weights]
    widths = [max(1, math.floor(q)) for q in quotas]
    while sum(widths) < dim:
        i = max(range(3), key=lambda v: quotas[v] - widths[v])
        widths[i] += 1
    while sum(widths) > dim:
        i = max((v for v in range(3) if widths[v] > 1), key=lambda v: widths[v] - quotas[v])
        widths[i] -= 1
    return widths


class ClinicalStage2(ContributionStage2):
    def __init__(self, classes, dim, config):
        super().__init__(classes, dim, config)
        self.mode = config["prototype_mode"]
        if self.mode not in MODES or classes != len(LABEL_NAMES):
            raise ValueError("Unexpected prototype mode or label schema")
        self.prior = [config["clinical_prior"][k] for k in LABEL_NAMES]
        self.widths = [allocate(row, dim) for row in self.prior]
        if self.mode == "baseline":
            return
        self.target_mode = "_target_" in self.mode
        self.anchor_mode = "_anchor_" in self.mode
        self.adaptive = self.mode.endswith("_adaptive")
        self.register_buffer("reference", torch.zeros(classes, 3, dim))
        # A local seed makes corresponding target and fusion projections start identically.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"])
            self.maps = nn.ModuleList(nn.ModuleList(nn.Linear(dim, n, bias=False) for n in widths)
                                      for widths in self.widths)
        self.maps.requires_grad_(not self.target_mode)
        if self.adaptive:
            self.patient = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, classes * dim))
            nn.init.zeros_(self.patient[-1].weight)
            nn.init.zeros_(self.patient[-1].bias)

    @torch.no_grad()
    def fit_reference(self, specific, labels):
        if self.mode == "baseline":
            return
        x = specific[:, ORDER].double()
        mean = x.mean(0)
        if self.anchor_mode:
            y = labels.double() - labels.double().mean(0)
            gram = y.T @ y
            gram.diagonal().add_(self.config["ridge_gamma"])
            reference = torch.linalg.solve(gram, y.T @ (x - mean).flatten(1)).reshape_as(self.reference)
        else:
            reference = mean.expand_as(self.reference)
        self.reference.copy_(reference)

    def clinical_features(self, specific):
        inputs = self.reference.unsqueeze(0)
        if self.adaptive:
            exams = specific[:, ORDER].unsqueeze(1)
            inputs = ((F.normalize(inputs, dim=-1) + F.normalize(exams, dim=-1))
                      if self.anchor_mode else exams.expand(-1, len(self.maps), -1, -1))
        blocks = []
        for i, maps in enumerate(self.maps):
            # Unit RMS per block gives a width-n block squared norm n.
            chunks = [F.normalize(layer(inputs[:, i, v]), dim=-1, eps=self.eps) * math.sqrt(layer.out_features)
                      for v, layer in enumerate(maps)]
            blocks.append(torch.cat(chunks, dim=-1))
        return torch.stack(blocks, dim=1)

    def forward(self, shared, specific, base):
        if self.mode == "baseline":
            return super().forward(shared, specific, base)
        mu = self.mean_encoder(self.class_ids)
        if self.adaptive:
            mu = mu + self.patient(shared).reshape(len(shared), *mu.shape)
        if self.target_mode:
            with torch.no_grad():
                target = self.clinical_features(specific)
            clinical_loss = (1 - F.cosine_similarity(mu, target, dim=-1)).mean()
        else:
            mu = F.layer_norm(mu + self.config["alpha"] * self.clinical_features(specific), (mu.shape[-1],))
            clinical_loss = mu.new_zeros(())
        if not self.adaptive:
            mu = mu.reshape_as(self.anchors)
        sigma = F.softplus(self.std_encoder(self.class_ids)) + self.eps
        prototypes = mu
        if self.training:
            noise = torch.randn_like(mu.expand(self.prototype_samples, *mu.shape))
            prototypes = (mu + sigma * noise).mean(0)
        query = self.query(prototypes)
        gates = (query @ self.key(specific).transpose(1, 2) / math.sqrt(query.shape[-1])).sigmoid()
        values = self.value(specific)
        weighted = gates[..., None] * values[:, None]
        scores = F.cosine_similarity((shared - self.shared_mean)[:, None], prototypes, dim=-1, eps=self.eps)
        return dict(mu=mu, sigma=sigma, gates=gates, scores=scores, values=values,
                    logits=self.heads_forward(shared, weighted), clinical_loss=clinical_loss,
                    specific_only=self.heads_forward(torch.zeros_like(shared), weighted),
                    shared_only=self.heads_forward(shared, torch.zeros_like(weighted)))

    def training_objective(self, shared, base, labels, result, epoch):
        loss, raw, weighted, extra = super().training_objective(shared, base, labels, result, epoch)
        if self.mode == "baseline":
            return loss, raw, weighted, extra
        if self.adaptive:
            # stage2_losses sums over valid diseases; additionally average over exams.
            raw["semantic_anchor"] = raw["semantic_anchor"] / len(labels)
            weighted["semantic_anchor"] = self.config["lambda_anchor"] * raw["semantic_anchor"]
        if self.target_mode:
            raw["clinical"] = result["clinical_loss"]
            weighted["clinical"] = self.config["lambda_clinical"] * raw["clinical"]
        return sum(weighted.values()), raw, weighted, extra
