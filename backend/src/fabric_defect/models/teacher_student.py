"""Teacher-Student feature distance for pixel-level anomaly maps."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class _ResNetFeatures(nn.Module):
    """Multi-scale feature extractor based on ResNet-18 layers 1-3."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return [f1, f2, f3]


class TeacherStudentAnomaly(nn.Module):
    """Pixel-level anomaly map via multi-scale teacher-student feature distance.

    The teacher is a frozen ImageNet-pretrained backbone. The student is a
    same-architecture network trained to mimic the teacher on defect-free
    fabric. At inference, regions where student features diverge from
    teacher features are flagged as anomalous.
    """

    def __init__(self):
        super().__init__()
        self.teacher = _ResNetFeatures(pretrained=True)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.student = _ResNetFeatures(pretrained=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        t_feats = self.teacher(x)
        s_feats = self.student(x)
        amap = torch.zeros((x.shape[0], 1, H, W), device=x.device, dtype=x.dtype)
        for tf, sf in zip(t_feats, s_feats, strict=False):
            d = ((tf - sf) ** 2).mean(dim=1, keepdim=True)
            d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
            amap = amap + d
        return amap

    def distillation_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Loss for training the student to mimic the teacher (used in training)."""
        with torch.no_grad():
            t_feats = self.teacher(x)
        s_feats = self.student(x)
        loss = sum(F.mse_loss(s, t) for s, t in zip(s_feats, t_feats, strict=False))
        return loss
