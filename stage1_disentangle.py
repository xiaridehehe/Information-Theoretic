"""Label-free shared prediction and view-specific residual reconstruction."""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from data.mrnet_multilabel import PLANES
from model import make_backbone
from stage1 import ViewEncoders, information_losses

TEACHER_DIMS = {"resnet18": 512, "dinov2": 384}
LOSS_WEIGHTS = {"prediction": "pred", "residual": "res", "consensus": "con", "redundancy": "red"}


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 512), nn.ReLU(), nn.Linear(512, outputs))


class DisentangleModel(ViewEncoders):
    def __init__(self, shared_mode, teacher_model, pretrained=True):
        super().__init__(pretrained)
        dim = TEACHER_DIMS[teacher_model]
        groups = (PLANES,) if shared_mode == "global" else tuple(combinations(PLANES, 2))
        self.groups = {"_".join(group): group for group in groups}
        self.fusions = nn.ModuleDict({key: mlp(len(group) * 512, 512)
                                      for key, group in self.groups.items()})
        self.predictors = nn.ModuleDict({
            key: nn.ModuleDict({view: mlp(512, dim) for view in group})
            for key, group in self.groups.items()
        })
        self.residual_predictors = nn.ModuleDict({view: mlp(512, dim) for view in PLANES})

    def encode(self, slices, counts):
        shared = self._by_plane(slices, counts, self.shared_encoders)
        specific = self._by_plane(slices, counts, self.specific_encoders)
        fused = {key: self.fusions[key](torch.cat([shared[v] for v in group], dim=1))
                 for key, group in self.groups.items()}
        return shared, specific, fused

    def forward(self, slices, counts):
        shared, specific, fused = self.encode(slices, counts)
        predictions = {
            view: [self.predictors[key][view](fused[key])
                   for key, group in self.groups.items() if view in group]
            for view in PLANES
        }
        residuals = {view: self.residual_predictors[view](specific[view]) for view in PLANES}
        return shared, specific, fused, predictions, residuals


def disentangle_losses(output, reference, config):
    shared, specific, _, predictions, residuals = output
    prediction_errors, residual_errors = {}, {}
    for view in PLANES:
        target = reference[view].detach()
        estimates = torch.stack(predictions[view])
        prediction_errors[view] = (estimates - target).square().mean()
        residual_target = target - estimates.mean(dim=0).detach()
        residual_errors[view] = F.mse_loss(residuals[view], residual_target)
    losses = {
        "prediction": sum(prediction_errors.values()) / len(PLANES),
        "residual": sum(residual_errors.values()) / len(PLANES),
        **information_losses(shared, specific, config),
    }
    weighted = {name: loss * config[f"lambda_{LOSS_WEIGHTS[name]}"]
                for name, loss in losses.items()}
    return sum(weighted.values()), losses, weighted, prediction_errors, residual_errors


class ReferenceTeacher(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.backbone = (make_backbone(pretrained=True, cbam=False) if name == "resnet18"
                         else torch.hub.load("facebookresearch/dinov2:main", "dinov2_vits14",
                                             trust_repo=True))
        self.patch_size = 14 if name == "dinov2" else 1
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, slices, counts, chunk_size):
        self.eval()
        features = []
        for chunk in slices.split(chunk_size):
            height, width = chunk.shape[-2:]
            patch = self.patch_size
            shape = ((height + patch - 1) // patch * patch, (width + patch - 1) // patch * patch)
            chunk = chunk.to(self.mean.device)
            if shape != (height, width):
                chunk = F.interpolate(chunk, shape, mode="bilinear", align_corners=False)
            features.append(self.backbone((chunk - self.mean) / self.std).cpu())
        pooled = [part.amax(dim=0) for part in torch.cat(features).split(counts)]
        return torch.stack(pooled).reshape(-1, len(PLANES), pooled[0].numel())
