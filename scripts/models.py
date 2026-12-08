"""Scratch architecture and SMP builders. Final notebook (40), cells 4, 5; Exp11 (28), cell 21."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

def scratch_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )

class ScratchUNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=4, base=16):
        super().__init__()
        channels = [base, base*2, base*4, base*8, base*16]
        self.enc = nn.ModuleList([
            scratch_block(in_ch, channels[0]),
            scratch_block(channels[0], channels[1]),
            scratch_block(channels[1], channels[2]),
            scratch_block(channels[2], channels[3]),
        ])
        self.bott = scratch_block(channels[3], channels[4])
        self.up = nn.ModuleList([
            nn.ConvTranspose2d(channels[i+1], channels[i], 2, stride=2)
            for i in (3, 2, 1, 0)
        ])
        self.dec = nn.ModuleList([
            scratch_block(channels[i]*2, channels[i])
            for i in (3, 2, 1, 0)
        ])
        self.head = nn.Conv2d(channels[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bott(x)
        for up, decoder, skip in zip(self.up, self.dec, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], dim=1))
        return self.head(x)

def build_smp_unet(encoder_name, in_channels):
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=in_channels,
        classes=4,
        activation=None,
    )
def build(arch, enc, inch):
    cls = smp.UnetPlusPlus if arch == "unetpp" else smp.Unet
    return cls(
        encoder_name=enc,
        encoder_weights=None,
        in_channels=inch,
        classes=4,
        activation=None,
    )

def build_effb3_unet():
    # SMP adapts the pretrained RGB encoder stem to one grayscale input channel.
    return smp.Unet(encoder_name="efficientnet-b3", encoder_weights="imagenet",
                    in_channels=1, classes=4, activation=None)
