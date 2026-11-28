import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

DEFAULT_EMBED_DIM = 128

class Wrapper(nn.Module):
    def __init__(self, *args):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            *args,
        ])
        
    def forward(self, x, emb=None):
        for block in self.blocks:
            if hasattr(block, 'adaLN_modulation'):
                x = block(x, emb)
            else:
                x = block(x)
        return x


def conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Module:
    """1x1 convolution."""
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)

class Upsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2)
        )

    def forward(self, x: Tensor):
        return self.block(x)
    

class Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, padding=1),
            nn.PixelUnshuffle(2)
        )

    def forward(self, x: Tensor):
        return self.block(x)

class GatedFFN(nn.Module):
    def __init__(self, channels: int, ratio: int = 2):
        super().__init__()

        hidden = channels * ratio
        self.fc1 = nn.Conv2d(channels, hidden * 2, kernel_size=1)
        self.act = nn.GELU()
        self.conv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: Tensor):
        x1, x2 = torch.chunk(self.fc1(x), 2, dim=1)
        x = self.fc2(self.act(x1) * self.conv(x2))
        return x


class LayerNorm(nn.Module):
    def __init__(self, in_channels, eps=1e-6, elementwise_affine=False):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: Tensor):
        x = x.permute(0, 2, 3, 1).contiguous()  # b, h, w, c
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()  # b, c, h, w
        return x


class Adapter(nn.Module):
    def __init__(self, in_ch, out_ch) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, (in_ch + out_ch) // 2, 1),
            nn.GELU(),
            nn.Conv2d((in_ch + out_ch) // 2, (in_ch + out_ch) // 2, 5, padding=2, groups=(in_ch + out_ch) // 2),
            nn.GELU(),
            nn.Conv2d((in_ch + out_ch) // 2, out_ch, 1),
        )
        self.branch2 = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.branch1(x) + self.branch2(x)
    


class ConvNext(nn.Module):
    def __init__(self, channels: int, 
                 ratio: int = 2,
                 embed_dim=DEFAULT_EMBED_DIM,
                 ):
        super().__init__()

        self.depthconv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.ffn = GatedFFN(channels, ratio=ratio)

        # layer norm
        self.norm = LayerNorm(channels)
        
        # AdaLN
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, out_features=channels * 3),
        )

        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
            
    def forward(self, x, emb):
        shift, scale, gamma = self.adaLN_modulation(emb).unsqueeze(-1).unsqueeze(-1).chunk(3, dim=1)
        res = x
        x = self.depthconv(x)
        x = self.norm(x)
        x = x * (1 + scale) + shift
        x = self.ffn(x)
        x = x * gamma + res
        return x
