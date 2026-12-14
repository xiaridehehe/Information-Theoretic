"""Low-dimensional residual bilinear interaction and CUDA stage measurements."""
from contextlib import contextmanager

import torch
from torch import nn

from global_resnet_contribution_clinical_bi import ClinicalBI, INTERVENTIONS, MODES

INTERACTION_DIMS = (32, 64, 128, 512)


class LowDimClinicalBI(ClinicalBI):
    architecture = "low_dim_residual_bilinear"

    def __init__(self, classes, dim, config):
        super().__init__(classes, dim, config)
        width = config["interaction_dim"]
        if type(width) is not int or width not in INTERACTION_DIMS:
            raise ValueError(f"interaction_dim must be one of {INTERACTION_DIMS}")
        # At width 512 retain the original BI modules and initialization exactly.
        if width != dim:
            with torch.random.fork_rng(devices=[]):
                self.query = nn.Linear(dim, width)
                self.key = nn.Linear(dim, width)
                self.output_projection = nn.Linear(width, dim, bias=False)
            self.norm = nn.LayerNorm(width, elementwise_affine=False) if config["interaction_layer_norm"] else nn.Identity()
        self.memory_stats = None

    @contextmanager
    def measure(self, stage):
        device = self.value.weight.device
        if self.memory_stats is None or device.type != "cuda":
            yield
            return
        torch.cuda.synchronize(device)
        start = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            yield
        finally:
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            self.memory_stats[stage] = (start, peak, peak - start, torch.cuda.max_memory_reserved(device))

    def interact(self, specific, prototypes):
        with self.measure("bilinear"):
            return super().interact(specific, prototypes)

    @torch.no_grad()
    def online_contribution(self, shared, values, base, labels, method):
        with self.measure("shapley"):
            return super().online_contribution(shared, values, base, labels, method)
