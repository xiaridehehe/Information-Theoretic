"""SKM-TEA adapters for the original disentanglement and prototype models."""
import torch
from torch import nn

from stage1_disentangle import DisentangleModel
from stage2 import Stage2Model


class SKMTEABackbone(DisentangleModel):
    def __init__(self, checkpoint, classes):
        config = checkpoint["config"]
        super().__init__(config["shared_mode"], config["teacher_model"], pretrained=False)
        self.load_state_dict(checkpoint["model"])
        self.shared_classifier = nn.Linear(512, classes)

    def forward(self, slices, counts):
        _, specific, fused = self.encode(slices, counts)
        shared = torch.stack(list(fused.values())).mean(dim=0)
        base = self.shared_classifier(shared)
        return dict(global_shared=shared, specific=specific, base_logits=base,
                    final_logits=torch.full_like(base, float("nan")))


class SKMTEASharedConcat(Stage2Model):
    def __init__(self, classes, config):
        super().__init__(classes, 512, 512, config["prototype_samples"], config["eps"],
                         classification="shared_concat", gate_mode="cosine")
