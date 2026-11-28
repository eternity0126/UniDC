import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from .compressor import Compressor
from .generator import Generator


class GenCodec(nn.Module):
    def __init__(
        self,
        compressor_kwargs: Optional[Dict[str, Any]] = None,
        generator_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()

        self.compressor = Compressor(**(compressor_kwargs or {}))
        self.generator = Generator(**(generator_kwargs or {}))

    def forward(self, x: torch.Tensor, lmb):
        out = self.compressor(x, lmb)
        x_hat = self.generator(
            x_t=out["x_t"],
            condition=out["condition"],
            emb=out["emb"],
        )

        return {
            **out,
            "x_hat": x_hat,
        }
    
    def compress(self, x: torch.Tensor, lmb) -> Dict[str, torch.Tensor]:
        out = self.compressor.compress(x, lmb)
        return out
    
    def decompress(self, compressed: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.compressor.decompress(
            **compressed
        )
        x_hat = self.generator(
            x_t=out["x_t"],
            condition=out["condition"],
            emb=out["emb"],
        )
        return x_hat