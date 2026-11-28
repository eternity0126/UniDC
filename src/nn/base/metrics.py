import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
from torchmetrics.image.dists import DeepImageStructureAndTextureSimilarity
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


class MetricsCollector(nn.Module):
    def __init__(self, lpips_net: str = "alex"):
        super().__init__()
        self.quality_metrics = nn.ModuleDict({
            "ms_ssim": MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0),
            "lpips": LearnedPerceptualImagePatchSimilarity(net_type=lpips_net, normalize=True),
            "dists": DeepImageStructureAndTextureSimilarity(reduction="mean"),
        })
        self.eval()
        self.requires_grad_(False)

    @staticmethod
    def _compute_bpp(
        num_pixels: int,
        likelihoods: Optional[Dict[str, Tensor]] = None,
        strings: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        if likelihoods is not None:
            res = {
                f"{k}_bpp": torch.log(v).sum() / (-math.log(2) * num_pixels)
                for k, v in likelihoods.items()
            }
            res["bpp"] = sum(res.values())
            return res

        if strings is not None:
            total_bits = 0
            for s in ([strings] if isinstance(strings, bytes) else strings):
                while isinstance(s, list):
                    s = s[0]
                assert isinstance(s, bytes), f"Expected bytes, got {type(s)}"
                total_bits += len(s) * 8
            return {"bpp": total_bits / num_pixels}

        return {}

    @torch.no_grad()
    def forward(
        self,
        imgs: Tensor,
        recons: Tensor,
        likelihoods: Optional[Dict[str, Tensor]] = None,
        strings: Optional[List[Any]] = None,
        metrics: Tuple[str, ...] = ("psnr", "ms_ssim", "lpips", "dists"),
    ) -> Dict[str, Any]:
        recons = recons.clamp(0, 1)
        num_pixels = imgs.shape[0] * imgs.shape[2] * imgs.shape[3]
        out = self._compute_bpp(num_pixels, likelihoods=likelihoods, strings=strings)

        if "psnr" in metrics:
            mse = F.mse_loss(recons, imgs)
            out["psnr"] = 10 * torch.log10(1.0 / mse.clamp_min(1e-10))

        for name in metrics:
            if name in self.quality_metrics:
                fn = self.quality_metrics[name]
                out[name] = fn(recons, imgs)
                fn.reset()

        return out
