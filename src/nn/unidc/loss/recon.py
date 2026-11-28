import lpips
import pyiqa
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconLoss(nn.Module):
    def __init__(
        self,
        w_distortion: float = 1.0,
        w_lpips_alex: float = 0.0,
        w_dists: float = 0.0,
    ):
        super().__init__()

        self.w_distortion = w_distortion
        self.w_lpips_alex = w_lpips_alex
        self.w_dists = w_dists

        self.lpips_alex = lpips.LPIPS(net="alex").eval() if w_lpips_alex > 0.0 else None
        self.dists = None

        self.requires_grad_(False)

    def forward(self, recon, gt):
        l1 = F.l1_loss(recon, gt, reduction="mean")
        loss = self.w_distortion * l1
        out = {"l1": l1}

        if self.lpips_alex is not None:
            lpips_alex = self.lpips_alex(recon, gt).mean()
            loss = loss + self.w_lpips_alex * lpips_alex
            out["lpips_alex"] = lpips_alex

        if self.w_dists > 0.0:
            if self.dists is None:
                self.dists = pyiqa.create_metric("dists", as_loss=True, device=recon.device).eval()
                self.dists.requires_grad_(False)
            dists = self.dists(0.5 * recon + 0.5, 0.5 * gt + 0.5).mean()
            loss = loss + self.w_dists * dists
            out["dists"] = dists

        out["loss"] = loss
        return out
