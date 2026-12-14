"""Clinical E5 disease prototypes with a residual bilinear interaction."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from global_resnet_contribution_clinical import ClinicalStage2
from stage2_contribution_ca import IntraViewContributionStage2

MODES = ("A1_anchor_target_global", "B2_feature_target_adaptive",
         "C1_anchor_fusion_global", "D2_feature_fusion_adaptive")
INTERVENTIONS = ("full", "no_interaction", "shuffle_prototype", "mean_prototype")


class ClinicalBI(ClinicalStage2):
    architecture = "residual_bilinear"
    evaluation_diagnostics = IntraViewContributionStage2.evaluation_diagnostics

    def __init__(self, classes, dim, config):
        if dim != 512 or config["prototype_mode"] not in MODES:
            raise ValueError("Clinical BI requires a 512-dimensional A1, B2, C1 or D2 prototype")
        super().__init__(classes, dim, config)
        self.intervention = "full"
        self.scale = config["interaction_alpha"]
        if not math.isfinite(self.scale) or self.scale < 0:
            raise ValueError("interaction_alpha must be finite and nonnegative")
        if type(config["interaction_layer_norm"]) is not bool or not 0 <= config["view_margin_max"] <= 2:
            raise ValueError("Expected boolean interaction_layer_norm and a cosine gap margin in [0, 2]")
        self.norm = nn.LayerNorm(dim, elementwise_affine=False) if config["interaction_layer_norm"] else nn.Identity()
        with torch.random.fork_rng(devices=[]):
            self.output_projection = nn.Linear(dim, dim, bias=False)

    def interact(self, specific, prototypes):
        if self.intervention not in INTERVENTIONS or (self.training and self.intervention != "full"):
            raise ValueError("Use interventions only during evaluation")
        if self.intervention == "shuffle_prototype":
            # Fixed derangement across diseases, identical for every patient and batch.
            prototypes = prototypes.roll(1, dims=-2)
        elif self.intervention == "mean_prototype":
            prototypes = prototypes.mean(-2, keepdim=True).expand_as(prototypes)
        q = self.query(prototypes).expand(len(specific), -1, -1).unsqueeze(2)
        k = self.key(specific).unsqueeze(1)
        value = self.value(specific)
        product = self.norm(q) * self.norm(k)
        alpha = 0.0 if self.intervention == "no_interaction" else self.scale
        residual = alpha * self.output_projection(product)
        return dict(values=value, product=product, residual=residual, features=value[:, None] + residual,
                    rank_scores=F.cosine_similarity(q, k, dim=-1, eps=self.eps))

    def classify(self, shared, specific, base_logits, prototypes):
        result = self.interact(specific, prototypes)
        return self.heads_forward(shared, result["features"]), result["rank_scores"]

    def forward(self, shared, specific, base):
        # ClinicalStage2 constructs and samples the prototype inline in forward.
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
        result = self.interact(specific, prototypes)
        features = result["features"]
        scores = F.cosine_similarity((shared - self.shared_mean)[:, None], prototypes, dim=-1, eps=self.eps)
        return dict(**result, mu=mu, sigma=sigma, clinical_loss=clinical_loss, scores=scores,
                    logits=self.heads_forward(shared, features),
                    specific_only=self.heads_forward(torch.zeros_like(shared), features),
                    shared_only=self.heads_forward(shared, torch.zeros_like(features)))

    def training_objective(self, shared, base, labels, result, epoch):
        # Only the original ranking objective consumes this legacy interface key.
        return super().training_objective(shared, base, labels, dict(result, gates=result["rank_scores"]), epoch)
