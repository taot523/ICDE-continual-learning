"""Sparse ResNet-18 compatible with SARL and the SI-SRC REM pipeline.

This is a clean-room implementation of the k-WTA behavior used by SARL's
public SparseResNet18 under the settings actually used there: zero boosting,
k_inference_factor=1, optional local channel-wise winners, and ReLU-style
suppression of non-positive activations. It intentionally avoids copying the
third-party NuPIC implementation bundled in the original repository.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)


class KWinners2dLite(nn.Module):
    """Top-k sparse activation used by SARL's sparse ResNet blocks.

    With ``local=True`` the top ``percent_on`` fraction of channels is retained
    independently at every spatial location. With ``local=False`` the top
    fraction is selected over the complete CxHxW activation map per sample.

    Ties at the kth threshold are retained, matching the non-strict k-winner
    behavior in the public SARL implementation.
    """

    def __init__(self, percent_on: float, local: bool = True, relu: bool = True):
        super().__init__()
        if not 0.0 < float(percent_on) < 1.0:
            raise ValueError("percent_on must be in (0, 1).")
        self.percent_on = float(percent_on)
        self.local = bool(local)
        self.relu = bool(relu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"KWinners2dLite expects BCHW, got shape={tuple(x.shape)}")

        if self.local:
            n = int(x.shape[1])
            k = max(1, int(round(n * self.percent_on)))
            if k >= n:
                return F.relu(x) if self.relu else x
            threshold = x.detach().kthvalue(n - k + 1, dim=1, keepdim=True).values
        else:
            flat = x.detach().flatten(1)
            n = int(flat.shape[1])
            k = max(1, int(round(n * self.percent_on)))
            if k >= n:
                return F.relu(x) if self.relu else x
            threshold = flat.kthvalue(n - k + 1, dim=1, keepdim=True).values
            threshold = threshold.view(x.shape[0], 1, 1, 1)

        if self.relu:
            threshold = threshold.clamp_min(0.0)
        mask = x.detach() >= threshold
        if self.relu:
            mask = mask & (x.detach() > 0)
        return x.masked_fill(~mask, 0.0)


class SparseBasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        percent_on: float = 0.9,
        local: bool = True,
        relu: bool = True,
        apply_kw: bool = True,
    ):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.apply_kw = bool(apply_kw)
        self.kw1 = KWinners2dLite(percent_on, local=local, relu=relu)
        self.kw2 = KWinners2dLite(percent_on, local=local, relu=relu)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn1(self.conv1(x))
        out = self.kw1(out) if self.apply_kw else F.relu(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.kw2(out) if self.apply_kw else F.relu(out)


class SparseResNet18(nn.Module):
    """SARL-style sparse ResNet18 with SI-SRC-compatible feature outputs."""

    def __init__(
        self,
        num_classes: int,
        kw_percent_on: Sequence[float] = (0.9, 0.9, 0.9, 0.9),
        local: bool = True,
        relu: bool = True,
        apply_kw: Sequence[int] = (1, 1, 1, 1),
    ):
        super().__init__()
        if len(kw_percent_on) != 4 or len(apply_kw) != 4:
            raise ValueError("kw_percent_on and apply_kw must each contain four values.")
        self.in_planes = 64
        self.conv1 = conv3x3(3, 64)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1, kw_percent_on[0], local, relu, bool(apply_kw[0]))
        self.layer2 = self._make_layer(128, 2, 2, kw_percent_on[1], local, relu, bool(apply_kw[1]))
        self.layer3 = self._make_layer(256, 2, 2, kw_percent_on[2], local, relu, bool(apply_kw[2]))
        self.layer4 = self._make_layer(512, 2, 2, kw_percent_on[3], local, relu, bool(apply_kw[3]))
        self.fc = nn.Linear(512, int(num_classes))

    def _make_layer(self, planes, num_blocks, stride, percent_on, local, relu, apply_kw):
        layers = [
            SparseBasicBlock(
                self.in_planes,
                planes,
                stride,
                percent_on=percent_on,
                local=local,
                relu=relu,
                apply_kw=apply_kw,
            )
        ]
        self.in_planes = planes
        for _ in range(num_blocks - 1):
            layers.append(
                SparseBasicBlock(
                    self.in_planes,
                    planes,
                    1,
                    percent_on=percent_on,
                    local=local,
                    relu=relu,
                    apply_kw=apply_kw,
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        x = F.relu(self.bn1(self.conv1(x)))
        l1 = self.layer1(x)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        feature = F.adaptive_avg_pool2d(l4, (1, 1)).flatten(1)
        logits = self.fc(feature)
        if return_features:
            return logits, {
                "layer1": l1,
                "layer2": l2,
                "layer3": l3,
                "layer4": l4,
                "penultimate": feature,
                "feat": feature,
            }
        return logits
