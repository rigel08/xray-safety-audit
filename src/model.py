"""ResNet18 with dropout, two output logits, and access to the penultimate features.

Three differences from a stock torchvision ResNet18, each needed by a later experiment:
  * dropout after every residual stage and before the head -> MC dropout has noise to sample
  * two outputs (normal, pneumonia) instead of one        -> the energy score is defined
  * features() returns the 512-d vector before the head   -> Mahalanobis shift detection
"""
import torch
from torch import nn
from torchvision import models

from src.config import HEAD_DROPOUT, STAGE_DROPOUT


class XrayNet(nn.Module):
    def __init__(self, pretrained: bool = True, stage_dropout: float = STAGE_DROPOUT,
                 head_dropout: float = HEAD_DROPOUT):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet18(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.stages = nn.ModuleList([resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4])
        self.stage_dropout = nn.Dropout2d(stage_dropout)  # drops whole channels
        self.pool = resnet.avgpool
        self.head_dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(resnet.fc.in_features, 2)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = self.stage_dropout(stage(x))
        return torch.flatten(self.pool(x), 1)

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_dropout(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.features(x))


def enable_mc_dropout(model: nn.Module) -> nn.Module:
    """Dropout ON, everything else (above all BatchNorm) in evaluation mode.

    model.train() would be wrong here: BatchNorm would then normalise each image using the other
    images in its batch and overwrite its stored statistics.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.train()
    return model


def get_device() -> torch.device:
    """Apple-silicon GPU (MPS) on a Mac, CUDA if present, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(path, device: torch.device) -> XrayNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = XrayNet(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()
