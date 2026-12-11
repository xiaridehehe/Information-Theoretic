"""Online diagnostic-contribution guidance for probabilistic Stage 2 prototypes."""
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F

from stage2 import Stage2Model, stage2_losses


EXPERIMENTS = {
    "baseline": ("shared_concat", False, None, False),
    "mask_only": ("shared_concat", True, None, False),
    "loo_rank": ("shared_concat", True, "loo", False),
    "shapley_rank": ("shared_concat", True, "shapley", False),
    "shapley_adaptive_rank": ("shared_concat", True, "shapley", True),
    "shapley_adaptive_rank_residual": ("residual", True, "shapley", True),
}
ALIASES = {f"E{i}": name for i, name in enumerate(EXPERIMENTS, 1)}


@contextmanager
def evaluation_mode(module):
    states = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, training in states:
            child.training = training


class ContributionStage2(Stage2Model):
    def __init__(self, classes, dim, config):
        self.profile = EXPERIMENTS[config["experiment"]]
        mode = config["prediction_mode"] or self.profile[0]
        super().__init__(classes, dim, dim, config["prototype_samples"], config["eps"],
                         classification=mode, gate_mode="dot")
        self.config = config
        coalitions = torch.tensor([[bool(i & (1 << v)) for v in range(3)] for i in range(8)])
        coefficients = torch.zeros(8, 3)
        for v in range(3):
            bit = 1 << v
            for i in range(8):
                if not i & bit:
                    size = bin(i).count("1")
                    weight = math.factorial(size) * math.factorial(2 - size) / math.factorial(3)
                    coefficients[i, v] -= weight
                    coefficients[i | bit, v] += weight
        self.register_buffer("coalitions", coalitions, persistent=False)
        self.register_buffer("shapley_coefficients", coefficients, persistent=False)
        self.register_buffer("contribution_ema", torch.zeros(classes), persistent=False)

    def heads_forward(self, shared, weighted_values):
        features = weighted_values.flatten(-2)
        if self.classification == "shared_concat":
            features = torch.cat((features, shared.unsqueeze(-2).expand(*features.shape[:-1], shared.shape[-1])), -1)
        return torch.cat([head(features[..., i, :]) for i, head in enumerate(self.heads)], dim=-1)

    def masked_logits(self, shared, values, base, masks):
        # masks is [B, 1 or 8, 3]. Mask after Value projection to remove its bias.
        weighted = values[:, None].masked_fill(~masks[..., None], 0)
        weighted = weighted[:, :, None].expand(-1, -1, len(self.heads), -1, -1)
        branch = self.heads_forward(shared[:, None], weighted)
        return (branch + base[:, None] if self.classification == "residual" else branch), branch

    def classify(self, shared, specific, base_logits, prototypes):
        query, key = self.query(prototypes), self.key(specific)
        gates = (query @ key.transpose(1, 2) / math.sqrt(query.shape[-1])).sigmoid()
        branch = self.heads_forward(shared, gates[..., None] * self.value(specific)[:, None])
        return (branch + base_logits if self.classification == "residual" else branch), gates

    def forward(self, shared, specific, base):
        mu = self.mean_encoder(self.class_ids)
        sigma = F.softplus(self.std_encoder(self.class_ids)) + self.eps
        prototypes = mu
        if self.training:
            noise = torch.randn_like(mu.expand(self.prototype_samples, -1, -1))
            prototypes = (mu + sigma * noise).mean(0)
        query, key = self.query(prototypes), self.key(specific)
        gates = (query @ key.transpose(1, 2) / math.sqrt(query.shape[-1])).sigmoid()
        values = self.value(specific)
        weighted = gates[..., None] * values[:, None]
        branch = self.heads_forward(shared, weighted)
        if self.classification == "residual":
            logits, shared_only, specific_only = base + branch, base, branch
        else:
            logits = branch
            # These are zero-feature interventions through the original concat head.
            shared_only = self.heads_forward(shared, torch.zeros_like(weighted))
            specific_only = self.heads_forward(torch.zeros_like(shared), weighted)
        scores = F.normalize(shared - self.shared_mean, dim=-1, eps=self.eps) @ F.normalize(
            prototypes, dim=-1, eps=self.eps).T
        return dict(logits=logits, gates=gates, mu=mu, sigma=sigma, scores=scores,
                    values=values, shared_only=shared_only, specific_only=specific_only)

    @torch.no_grad()
    def online_contribution(self, shared, values, base, labels, method):
        with evaluation_mode(self.heads):
            logits, branch = self.masked_logits(shared.detach(), values.detach(), base.detach(),
                                               self.coalitions.unsqueeze(0))
        utility = -F.binary_cross_entropy_with_logits(logits.float(), labels[:, None].expand_as(logits),
                                                       reduction="none")
        if method == "loo":
            contribution = utility[:, 7, :, None] - utility[:, [6, 5, 3], :].transpose(1, 2)
        else:
            contribution = utility.transpose(1, 2) @ self.shapley_coefficients
            torch.testing.assert_close(contribution.sum(-1), utility[:, 7] - utility[:, 0],
                                       atol=2e-6, rtol=2e-5)
        return contribution, branch[:, 0], logits[:, 0]

    def contribution_rank(self, gates, contribution, adaptive):
        cfg = self.config
        with torch.no_grad():
            centered = contribution - contribution.mean(-1, keepdim=True)
            if self.training:
                beta = cfg["contribution_ema_beta"]
                self.contribution_ema.lerp_(centered.square().mean((0, 2)), 1 - beta)
            rms = (self.contribution_ema + cfg["eps"]).sqrt().clamp_min(cfg["contribution_rms_min"])
            raw_gap = contribution[..., :, None] - contribution[..., None, :]
            gap = raw_gap / rms[None, :, None, None]
            valid = (raw_gap > cfg["absolute_contribution_threshold"]) & (gap > cfg["contribution_threshold"])
            margin = cfg["view_margin_max"]
            if adaptive:
                margin = margin * (gap / cfg["contribution_temperature"]).tanh()
        gate_gap = gates[..., :, None] - gates[..., None, :]
        penalty = (margin - gate_gap).relu().masked_fill(~valid, 0)
        return penalty.sum() / valid.sum().clamp_min(1), valid, gate_gap.detach()

    def training_objective(self, shared, base, labels, result, epoch):
        cfg = self.config
        _, raw, weighted, _, _ = stage2_losses(self, result, labels, cfg)
        _, masking, method, adaptive = self.profile
        extras = {}
        if masking and cfg["lambda_mask"]:
            masks = self.coalitions[torch.randint(8, (len(labels), 1), device=labels.device)]
            logits, _ = self.masked_logits(shared, result["values"], base, masks)
            raw["masked"] = F.binary_cross_entropy_with_logits(logits[:, 0], labels)
            weighted["masked"] = cfg["lambda_mask"] * raw["masked"]
        if method:
            contribution, empty_branch, empty_logits = self.online_contribution(shared, result["values"], base, labels, method)
            ranking, valid, gaps = self.contribution_rank(result["gates"], contribution, adaptive)
            ramp = min(1., max(0., (epoch - cfg["contribution_warmup"]) / cfg["contribution_ramp"]))
            raw["contribution"] = ranking
            weighted["contribution"] = cfg["lambda_contrib"] * ramp * ranking
            extras = dict(contribution=contribution, empty_branch=empty_branch, empty_logits=empty_logits,
                          valid_pairs=valid, pair_agreement=(gaps > 0) & valid)
        return sum(weighted.values()), raw, weighted, extras
