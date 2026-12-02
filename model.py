import torch
from torch import nn
# Load Pillow before torchvision when importing the model on its own.
from PIL import Image as _pillow_image
from torchvision.models import ResNet18_Weights, resnet18


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        mean = self.channel_mlp(x.mean(dim=(2, 3), keepdim=True))
        maximum = self.channel_mlp(x.amax(dim=(2, 3), keepdim=True))
        x = x * (mean + maximum).sigmoid()
        stats = torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)
        return x * self.spatial(stats).sigmoid()


def make_backbone(pretrained=True, cbam=True):
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if cbam:
        backbone.layer4 = nn.Sequential(backbone.layer4[0], CBAM(512), backbone.layer4[1])
    backbone.fc = nn.Identity()
    return backbone


class ResNetCBAM(nn.Module):
    def __init__(self, pretrained=True, cbam=True, dropout=0.0):
        super().__init__()
        self.backbone = make_backbone(pretrained, cbam)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(3 * 512, 3)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def encode_views(self, views):
        if len(views) != 3 or any(
            view.ndim != 4 or view.shape[0] == 0 or view.shape[1] != 3 for view in views
        ):
            raise ValueError("Expected three nonempty views with shape [slices, 3, H, W]")
        lengths = [view.shape[0] for view in views]
        return self.encode_packed_views(torch.cat(views, dim=0), lengths)[0]

    def encode_packed_views(self, slices, lengths):
        if slices.ndim != 4 or slices.shape[1] != 3:
            raise ValueError("Expected packed slices with shape [total_slices, 3, H, W]")
        if not lengths or len(lengths) % 3 or min(lengths) < 1 or sum(lengths) != slices.shape[0]:
            raise ValueError("Slice counts must describe three nonempty views per exam")
        features = self.backbone((slices - self.mean) / self.std)
        pooled = torch.stack([part.max(dim=0).values for part in features.split(lengths)])
        return pooled.reshape(-1, 3, features.shape[-1])

    def forward(self, views, slice_counts=None):
        tokens = self.encode_views(views)[None] if slice_counts is None else self.encode_packed_views(views, slice_counts)
        return self.classifier(self.dropout(tokens.flatten(start_dim=1)))

