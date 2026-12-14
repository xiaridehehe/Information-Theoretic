"""Clinical E5 prototypes with independent, within-view token attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from global_resnet_contribution_clinical import ClinicalStage2
from stage2_contribution_ca import IntraViewContributionStage2

MODES = ("A1_anchor_target_global", "B2_feature_target_adaptive",
         "C1_anchor_fusion_global", "D2_feature_fusion_adaptive")


class ClinicalCA(ClinicalStage2):
    architecture = IntraViewContributionStage2.architecture
    tokenize = IntraViewContributionStage2.tokenize
    classify = IntraViewContributionStage2.classify
    evaluation_diagnostics = IntraViewContributionStage2.evaluation_diagnostics

    def __init__(self, classes, dim, config):
        if dim != 512 or config["prototype_mode"] not in MODES:
            raise ValueError("Clinical CA requires a 512-dimensional A1, B2, C1 or D2 prototype")
        super().__init__(classes, dim, config)
        # Keep the clinical control's random stream for the first shuffled epoch.
        with torch.random.fork_rng(devices=[]):
            self.token_maps = nn.ModuleList(nn.Linear(64, 512) for _ in range(8))

    def attend(self, specific, prototypes):
        if prototypes.ndim == 2:
            return IntraViewContributionStage2.attend(self, specific, prototypes)
        tokens = self.tokenize(specific)
        query, key = self.query(prototypes), self.key(tokens)
        scores = torch.einsum("bcd,bvtd->bcvt", query, key) / math.sqrt(query.shape[-1])
        attention = scores.softmax(dim=-1)
        attended = torch.einsum("bcvt,bvtd->bcvd", attention, self.value(tokens))
        matched_key = torch.einsum("bcvt,bvtd->bcvd", attention, key)
        similarity = F.cosine_similarity(query[:, :, None], matched_key, dim=-1, eps=self.eps)
        return attended, attention, (3 * similarity).sigmoid()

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
        attended, attention, rank_scores = self.attend(specific, prototypes)
        scores = F.cosine_similarity((shared - self.shared_mean)[:, None], prototypes, dim=-1, eps=self.eps)
        return dict(mu=mu, sigma=sigma, clinical_loss=clinical_loss, scores=scores,
                    values=self.value(specific), attention=attention, attended=attended, rank_scores=rank_scores,
                    logits=self.heads_forward(shared, attended),
                    specific_only=self.heads_forward(torch.zeros_like(shared), attended),
                    shared_only=self.heads_forward(shared, torch.zeros_like(attended)))

    def training_objective(self, shared, base, labels, result, epoch):
        # Only the original ranking objective consumes this legacy interface key.
        return super().training_objective(shared, base, labels, dict(result, gates=result["rank_scores"]), epoch)
