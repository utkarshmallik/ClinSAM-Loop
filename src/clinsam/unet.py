"""The auxiliary U-Net that learns online from corrections.

``UNet`` reproduces the network the official AuxOL code uses: the classic U-Net (Ronneberger et
al., MICCAI 2015) in its common PyTorch form. Every block is two 3x3 conv + BatchNorm + ReLU,
there are 4 max-pool downsamplings and 4 bilinear upsamplings with skip connections, and a 1x1
output conv. With ``bilinear=True`` and base width 64 it has about 17.3M parameters, the number
the AuxOL paper reports. It is written here from that description, not copied.

``ResNetUNet`` is the optional ImageNet-pretrained variant (AuxOL Sec. III-B mentions starting
from a pretrained encoder with a random decoder). It uses a torchvision ResNet-34 encoder.

Both return **logits** of shape (B, 1, H, W) for inputs of shape (B, C, H, W). C is 4 by
default: RGB plus SAM's mask.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int, cmid: int | None = None):
        super().__init__()
        cmid = cmid or cout
        self.net = nn.Sequential(
            nn.Conv2d(cin, cmid, 3, padding=1, bias=False), nn.BatchNorm2d(cmid), nn.ReLU(inplace=True),
            nn.Conv2d(cmid, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(cin, cout))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(cin, cout, cin // 2)
        else:
            self.up = nn.ConvTranspose2d(cin, cin // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(cin, cout)

    def forward(self, x, skip):
        x = self.up(x)
        dy, dx = skip.shape[2] - x.shape[2], skip.shape[3] - x.shape[3]
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, n_classes: int = 1, bilinear: bool = True, base: int = 64):
        super().__init__()
        f = 2 if bilinear else 1
        b = base
        self.inc = DoubleConv(in_channels, b)
        self.down1, self.down2, self.down3 = Down(b, 2 * b), Down(2 * b, 4 * b), Down(4 * b, 8 * b)
        self.down4 = Down(8 * b, 16 * b // f)
        self.up1 = Up(16 * b, 8 * b // f, bilinear)
        self.up2 = Up(8 * b, 4 * b // f, bilinear)
        self.up3 = Up(4 * b, 2 * b // f, bilinear)
        self.up4 = Up(2 * b, b, bilinear)
        self.outc = nn.Conv2d(b, n_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class ResNetUNet(nn.Module):
    """U-Net decoder on a torchvision ResNet-34 encoder (optionally ImageNet weights)."""

    def __init__(self, in_channels: int = 4, n_classes: int = 1, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34
        enc = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        if in_channels != 3:  # keep the RGB filters, start the extra channel(s) at their mean
            w = enc.conv1.weight.data
            conv = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            conv.weight.data[:, :3] = w
            if in_channels > 3:
                conv.weight.data[:, 3:] = w.mean(dim=1, keepdim=True)
            enc.conv1 = conv
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)            # 1/2, 64
        self.pool = enc.maxpool                                             # 1/4
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4  # 64,128,256,512
        self.d4 = DoubleConv(512 + 256, 256)
        self.d3 = DoubleConv(256 + 128, 128)
        self.d2 = DoubleConv(128 + 64, 64)
        self.d1 = DoubleConv(64 + 64, 64)
        self.d0 = DoubleConv(64, 32)
        self.outc = nn.Conv2d(32, n_classes, 1)
        # ImageNet statistics for the RGB channels; the SAM channel is left as is
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _up_cat(x, skip, block):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return block(torch.cat([x, skip], dim=1))

    def forward(self, x):
        h, w = x.shape[2:]
        x = torch.cat([(x[:, :3] - self.mean) / self.std, x[:, 3:]], dim=1)
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        y = self._up_cat(s4, s3, self.d4)
        y = self._up_cat(y, s2, self.d3)
        y = self._up_cat(y, s1, self.d2)
        y = self._up_cat(y, s0, self.d1)
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return self.outc(self.d0(y))


def build_unet(kind: str = "unet", in_channels: int = 4, base: int = 64, bilinear: bool = True,
               pretrained: bool = False) -> nn.Module:
    if kind == "unet":
        return UNet(in_channels, 1, bilinear=bilinear, base=base)
    if kind == "resnet34_unet":
        return ResNetUNet(in_channels, 1, pretrained=pretrained)
    raise ValueError(f"unknown U-Net kind '{kind}'")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
