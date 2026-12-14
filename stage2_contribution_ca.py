"""E5 without random masking, with prototype queries within each MRI view."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from stage2_contribution import ContributionStage2


class IntraViewContributionStage2(ContributionStage2):
    architecture = "intra_view_cross_attention"

    def __init__(self, classes, dim, config):
        if (dim != 512 or config["experiment"] != "shapley_adaptive_rank"
                or config["prediction_mode"] != "shared_concat"
                or config["backbone_mode"] != "finetune" or config["lambda_mask"] != 0):
            raise ValueError("E5-no-mask-CA requires E5, shared_concat, finetune and lambda_mask=0")
        super().__init__(classes, dim, config)
        self.token_maps = nn.ModuleList(nn.Linear(64, 512) for _ in range(8))

    def tokenize(self, specific):
        if specific.ndim != 3 or specific.shape[1:] != (3, 512):
            raise ValueError("specific features must have shape [B, 3, 512]")
        tokens = torch.stack([layer(chunk) for layer, chunk in
                              zip(self.token_maps, specific.split(64, dim=-1))], dim=-2)
        return tokens - tokens.mean(dim=-2, keepdim=True) + specific.unsqueeze(-2)

    def attend(self, specific, prototypes):
        tokens = self.tokenize(specific)
        query, key, value = self.query(prototypes), self.key(tokens), self.value(tokens)
        scores = torch.einsum("cd,bvtd->bcvt", query, key) / math.sqrt(query.shape[-1])
        attention = scores.softmax(dim=-1)
        attended = torch.einsum("bcvt,bvtd->bcvd", attention, value)
        matched_key = torch.einsum("bcvt,bvtd->bcvd", attention, key)
        similarity = F.cosine_similarity(query[None, :, None], matched_key, dim=-1, eps=self.eps)
        return attended, attention, (3.0 * similarity).sigmoid()

    def classify(self, shared, specific, base_logits, prototypes):
        attended, attention, _ = self.attend(specific, prototypes)
        return self.heads_forward(shared, attended), attention

    def forward(self, shared, specific, base):
        mu = self.mean_encoder(self.class_ids)
        sigma = F.softplus(self.std_encoder(self.class_ids)) + self.eps
        prototypes = mu
        if self.training:
            noise = torch.randn_like(mu.expand(self.prototype_samples, -1, -1))
            prototypes = (mu + sigma * noise).mean(0)
        attended, attention, rank_scores = self.attend(specific, prototypes)
        scores = F.normalize(shared - self.shared_mean, dim=-1, eps=self.eps) @ F.normalize(
            prototypes, dim=-1, eps=self.eps).T
        return dict(
            logits=self.heads_forward(shared, attended), mu=mu, sigma=sigma, scores=scores,
            values=self.value(specific), attention=attention, rank_scores=rank_scores,
            shared_only=self.heads_forward(shared, torch.zeros_like(attended)),
            specific_only=self.heads_forward(torch.zeros_like(shared), attended),
            attended=attended,
        )

    def training_objective(self, shared, base, labels, result, epoch):
        # The inherited ranking objective consumes a scalar per view. The CA
        # classifier does not use these scores to scale the attended features.
        return super().training_objective(shared, base, labels,
                                          dict(result, gates=result["rank_scores"]), epoch)

    @torch.no_grad()
    def evaluation_diagnostics(self, shared, base, labels, result):
        if self.training:
            raise RuntimeError("evaluation diagnostics require eval mode to keep contribution EMA fixed")
        phi, empty_branch, empty_logits = self.online_contribution(shared, result["values"], base, labels, "shapley")
        _, valid, gaps = self.contribution_rank(result["rank_scores"], phi, adaptive=True)
        return dict(contribution=phi, empty_branch=empty_branch, empty_logits=empty_logits,
                    valid_pairs=valid, pair_agreement=(gaps > 0) & valid)
