from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from data.mrnet_multilabel import PLANES
from model import make_backbone


@contextmanager
def freeze_batch_norm(encoders):
    norms = [(module, module.training) for module in encoders.modules()
             if isinstance(module, nn.BatchNorm2d)]
    try:
        for module, _ in norms:
            module.eval()
        yield
    finally:
        for module, training in norms:
            module.train(training)


class ViewEncoders(nn.Module):
    """Packed exam inference with per-view features in PLANES order."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.shared_encoders = nn.ModuleDict({plane: make_backbone(pretrained) for plane in PLANES})
        self.specific_encoders = nn.ModuleDict({plane: make_backbone(pretrained) for plane in PLANES})
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _encode_plane(self, encoder, views, counts):
        features = encoder((torch.cat(views) - self.mean) / self.std)
        return torch.stack([part.max(dim=0).values for part in features.split(counts)])

    def _by_plane(self, slices, counts, encoders):
        views = slices.split(counts)
        return {
            plane: self._encode_plane(encoders[plane], views[i::3], counts[i::3])
            for i, plane in enumerate(PLANES)
        }

class Stage1Model(ViewEncoders):
    def __init__(self, pretrained=True):
        super().__init__(pretrained)
        self.shared_fusion = nn.Sequential(nn.Linear(1536, 512), nn.ReLU(), nn.Linear(512, 512))
        self.shared_classifier = nn.Linear(512, 3)
        self.complement = nn.Sequential(nn.Linear(1536, 512), nn.ReLU(), nn.Linear(512, 3))

    def forward(self, slices, counts, background=None):
        shared = self._by_plane(slices, counts, self.shared_encoders)
        specific = self._by_plane(slices, counts, self.specific_encoders)
        global_shared = self.shared_fusion(torch.cat(tuple(shared.values()), dim=1))
        base = self.shared_classifier(global_shared)
        delta = self.complement(torch.cat(tuple(specific.values()), dim=1))
        output = dict(shared=shared, specific=specific, global_shared=global_shared,
                      base_logits=base, final_logits=base.detach() + delta)
        if background is not None:
            with freeze_batch_norm(self.shared_encoders), torch.no_grad():
                output["background"] = self._by_plane(background, counts, self.shared_encoders)
        return output


LOSS_KEYS = {"semantic": "sem", "consensus": "con", "redundancy": "red",
             "complement": "comp", "purification": "pur"}


def mutual_information(x, z, temperature, eps):
    if x.shape[0] == 1:
        # A single exam gives an outer product with independent marginals.
        return (x.sum() + z.sum()) * 0.0
    with torch.autocast(device_type=x.device.type, enabled=False):
        px = (x.float() / temperature).softmax(dim=1)
        pz = (z.float() / temperature).softmax(dim=1)
        joint = px.T @ pz / x.shape[0]
        joint = joint / joint.sum()
        independent = joint.sum(1, keepdim=True) * joint.sum(0, keepdim=True)
        return (joint * (joint.clamp_min(eps).log() - independent.clamp_min(eps).log())).sum()


def information_losses(shared, specific, config):
    def mi(x, z):
        return mutual_information(x, z, config["mi_temperature"], config["mi_eps"])

    a, b, c = shared.values()
    losses = dict.fromkeys(("consensus", "redundancy"), a.new_zeros(()))
    if config["lambda_con"]:
        losses["consensus"] = -(mi(a, b) + mi(a, c) + mi(b, c)) / 3
    if config["lambda_red"]:
        losses["redundancy"] = sum(mi(shared[v], specific[v]) for v in PLANES) / 3
    return losses


def stage1_losses(output, target, config):
    losses = dict.fromkeys(LOSS_KEYS, target.new_zeros(()))
    shared, specific = output["shared"], output["specific"]
    if config["lambda_sem"]:
        losses["semantic"] = F.binary_cross_entropy_with_logits(output["base_logits"], target)
    losses.update(information_losses(shared, specific, config))
    if config["lambda_comp"]:
        losses["complement"] = F.binary_cross_entropy_with_logits(output["final_logits"], target)
    if config["lambda_pur"]:
        bg = output["background"]
        losses["purification"] = sum(
            mutual_information(branch[v], bg[v], config["mi_temperature"], config["mi_eps"])
            for branch in (shared, specific) for v in PLANES
        ) / 6
    weighted = {name: value * config[f"lambda_{LOSS_KEYS[name]}"] for name, value in losses.items()}
    return sum(weighted.values()), losses, weighted
