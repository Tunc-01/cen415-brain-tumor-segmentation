"""U-Net baseline and our re-implementation of the attention-based residual U-Net
of Naqvi & Seeja (IEEE Access, vol. 13, 2025).

Code provenance: written for this project from the papers' descriptions; no code was
copied from the authors or any repository.

What [1] describes, and how each part is built here:
  * full pre-activation residual blocks throughout the network  -> PreActBlock
    (He et al., ECCV 2016: BN-ReLU-Conv twice plus identity / 1x1 shortcut)
  * an improved multi-scale context attention (IMCA) module in the encoder,
    containing a BAM component                                  -> IMCA + BAM
  * Squeeze-and-Excitation modules in the decoder               -> SE
Design choices NOT specified in the sources available to us (documented in the
report as our assumptions): IMCA is placed on the deepest encoder features
(bottleneck) and uses parallel 1x1 / dilated 3x3 (rates 1,2,4) / image-pooling
branches; base width 32; transposed-conv up-sampling.

One class, three switches, gives every model in the study:
  SegNet(residual=False, imca=False, se=False)  == plain U-Net
  SegNet(residual=True,  imca=True,  se=True)   == Att-ResU-Net (full model)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(cin, cout, k=3, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=dilation * (k // 2), dilation=dilation, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DoubleConv(nn.Module):
    """Plain U-Net block: (Conv-BN-ReLU) x 2."""
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(conv_bn_relu(cin, cout), conv_bn_relu(cout, cout))

    def forward(self, x):
        return self.body(x)


class PreActBlock(nn.Module):
    """Full pre-activation residual block."""
    def __init__(self, cin, cout):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.shortcut = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return out + self.shortcut(x)


class SE(nn.Module):
    """Squeeze-and-Excitation (Hu et al., CVPR 2018)."""
    def __init__(self, ch, r=8):
        super().__init__()
        hidden = max(ch // r, 4)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, hidden, 1), nn.ReLU(inplace=True),
                                nn.Conv2d(hidden, ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class BAM(nn.Module):
    """Bottleneck Attention Module (Park et al., BMVC 2018):
    F' = F * (1 + sigmoid(Mc(F) + Ms(F)))."""
    def __init__(self, ch, r=16, dilation=4):
        super().__init__()
        hidden = max(ch // r, 8)
        self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, hidden, 1),
                                     nn.BatchNorm2d(hidden), nn.ReLU(inplace=True), nn.Conv2d(hidden, ch, 1))
        self.spatial = nn.Sequential(
            nn.Conv2d(ch, hidden, 1), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=dilation, dilation=dilation), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=dilation, dilation=dilation), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1))

    def forward(self, x):
        att = torch.sigmoid(self.channel(x) + self.spatial(x))   # (B,C,1,1)+(B,1,H,W)
        return x * (1 + att)


class IMCA(nn.Module):
    """Multi-scale context attention: parallel multi-rate branches + image pooling,
    1x1 fusion, BAM re-weighting, residual connection."""
    def __init__(self, ch, rates=(1, 2, 4)):
        super().__init__()
        b = ch // 4
        self.branches = nn.ModuleList([conv_bn_relu(ch, b, 1)] + [conv_bn_relu(ch, b, 3, r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, b, 1), nn.ReLU(inplace=True))
        self.fuse = conv_bn_relu(b * (len(rates) + 2), ch, 1)
        self.bam = BAM(ch)

    def forward(self, x):
        h, w = x.shape[-2:]
        feats = [br(x) for br in self.branches]
        feats.append(self.pool(x).expand(-1, -1, h, w))
        return x + self.bam(self.fuse(torch.cat(feats, 1)))


class SegNet(nn.Module):
    def __init__(self, in_ch=4, n_classes=4, base=32, residual=True, imca=True, se=True):
        super().__init__()
        Block = PreActBlock if residual else DoubleConv
        chs = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList()
        c = in_ch
        for ch in chs:
            self.enc.append(Block(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.imca = IMCA(chs[-1]) if imca else nn.Identity()
        self.up, self.dec, self.se = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(len(chs) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2))
            self.dec.append(Block(chs[i - 1] * 2, chs[i - 1]))
            self.se.append(SE(chs[i - 1]) if se else nn.Identity())
        # Pre-activation blocks end without BN-ReLU, so add one before the head.
        self.out_norm = nn.Sequential(nn.BatchNorm2d(base), nn.ReLU(inplace=True)) if residual else nn.Identity()
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            if i > 0:
                x = self.pool(x)
            x = blk(x)
            skips.append(x)
        x = self.imca(skips.pop())
        for up, dec, se in zip(self.up, self.dec, self.se):
            x = up(x)
            x = se(dec(torch.cat([x, skips.pop()], 1)))
        return self.head(self.out_norm(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
