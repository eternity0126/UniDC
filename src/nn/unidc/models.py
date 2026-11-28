import math
from typing import Any, Dict, List, Optional

import torch

from src.nn.base import BasicTrainer
from .codec import GenCodec
from .loss import Discriminator, ReconLoss


class UniDC(BasicTrainer):
    """Unified trainer for UniDC Stage 1 (reconstruction) and Stage 2 (GAN fine-tuning).

    Set ``loss_kwargs["w_gan"] > 0`` to enable the DINOv2-based GAN discriminator (Stage 2).
    """

    def __init__(
        self,
        lmbda_range: List[float],
        val_lmbda: Optional[List[float]] = None,
        test_lmbda: Optional[List[float]] = None,
        compressor_kwargs: Optional[Dict[str, Any]] = None,
        generator_kwargs: Optional[Dict[str, Any]] = None,
        loss_kwargs: Optional[Dict[str, Any]] = None,
        ckpt_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.strict_loading = False

        # lambda settings
        self.lmbda_range = lmbda_range
        self.val_lmbda = val_lmbda if val_lmbda is not None else lmbda_range
        self.test_lmbda = test_lmbda if test_lmbda is not None else self.val_lmbda

        # codec
        self.codec = GenCodec(
            compressor_kwargs=compressor_kwargs or {},
            generator_kwargs=generator_kwargs or {},
        )

        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self.load_state_dict(state_dict, strict=False)

        # losses
        loss_kwargs = dict(loss_kwargs or {})
        self.w_gan = float(loss_kwargs.pop("w_gan", 0.0))
        self.use_gan = self.w_gan > 0.0
        self.recon_loss = ReconLoss(**loss_kwargs)

        self.disc = None
        if self.use_gan:
            self.disc = Discriminator(
                cv_type="dinov2_reg",
                output_type="conv_multi_level",
                loss_type="multilevel_sigmoid_s",
            )
            self.disc.requires_grad_(False)
            self.disc.decoder.requires_grad_(True)
            self.disc.train()

    def sample_lmb(self):
        lmbda_low, lmbda_high = min(self.lmbda_range), max(self.lmbda_range)
        a, b = math.log(lmbda_low), math.log(lmbda_high)
        u = torch.rand(1, device=self.device)
        return torch.exp(a + (b - a) * u)

    def training_step(self, batch, batch_idx):
        if self.use_gan:
            opt_g, opt_d = self.optimizers()
        else:
            opt_g = self.optimizers()

        x = batch
        lmbda = self.sample_lmb()
        out = self.codec(x, lmb=lmbda)
        x_hat = out["x_hat"]

        num_pixels = x.size(0) * x.size(2) * x.size(3)
        y_bpp = out["likelihoods"]["y"].log().sum() / (-math.log(2) * num_pixels)
        z_bpp = out["likelihoods"]["z"].log().sum() / (-math.log(2) * num_pixels)
        bpp = y_bpp + z_bpp

        pixel_loss_dict = self.recon_loss(x_hat, x)
        loss = lmbda * bpp + pixel_loss_dict.pop("loss")

        train_metrics = {"bpp": bpp, **pixel_loss_dict}
        bar_metrics = {"step": self.global_step, "bpp": bpp, **pixel_loss_dict}

        if self.use_gan:
            opt_g.zero_grad()
            loss_adv = self.disc(x_hat, for_G=True).mean()
            loss = loss + self.w_gan * loss_adv
            self.manual_backward(loss)
            torch.nn.utils.clip_grad_norm_(self.codec.parameters(), 1.0)
            opt_g.step()

            opt_d.zero_grad()
            loss_real = self.disc(x.detach(), for_real=True).mean()
            loss_fake = self.disc(x_hat.detach(), for_real=False).mean()
            self.manual_backward((loss_real + loss_fake) * self.w_gan)
            torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
            opt_d.step()

            train_metrics.update({
                "loss": loss,
                "loss_adv": loss_adv,
                "loss_real": loss_real,
                "loss_fake": loss_fake,
            })
        else:
            opt_g.zero_grad()
            self.manual_backward(loss)
            torch.nn.utils.clip_grad_norm_(self.codec.parameters(), 1.0)
            opt_g.step()

            train_metrics["loss"] = loss
            bar_metrics.update({"z_bpp": z_bpp, "y_bpp": y_bpp})

        self.log_train_metrics(train_metrics)
        self.bar_metrics(bar_metrics)

    def validation_step(self, batch, batch_idx):
        x = batch

        for lmbda in self.val_lmbda:
            out = self.codec(x, lmb=lmbda)
            x_hat = out["x_hat"]

            # Convert from [-1, 1] to [0, 1] for metric calculation
            original = x * 0.5 + 0.5
            recon = x_hat * 0.5 + 0.5

            metrics = self.metrics_collector(original, recon, likelihoods=out["likelihoods"])
            self.log_val_metrics({f"{k}{lmbda:.2f}": v for k, v in metrics.items()})

            if batch_idx == 0:
                self.log_images(
                    f"images/images{lmbda:.2f}",
                    torch.cat([original, recon], dim=3),
                )

    def on_test_start(self):
        self.codec.compressor.update()

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x = batch["image"]
        x_ori = batch["ori_image"]
        filename = batch["filename"][0]
        dataset = batch["dataset"][0]

        for lmbda in self.test_lmbda:
            model_name = f"{dataset}/{lmbda:.4f}"

            with self.timer("compress", model_name):
                out_compress = self.codec.compress(x, lmb=lmbda)
            with self.timer("decompress", model_name):
                with self.timer("codec", model_name):
                    out = self.codec.compressor.decompress(**out_compress)
                with self.timer("unet", model_name):
                    model_pred = self.codec.generator.backbone(out["condition"], out["emb"])
                    denoised_latent = out["x_t"] - model_pred
                with self.timer("sd_decoder", model_name):
                    x_hat = self.codec.generator.decoder(
                        denoised_latent / self.codec.generator.scaling_factor
                    )

            x_hat = torch.nn.functional.pad(x_hat, pad=batch["pad"], mode="reflect")

            original = x_ori * 0.5 + 0.5
            recon = x_hat * 0.5 + 0.5

            metrics = self.metrics_collector(original, recon, strings=out_compress["strings"])
            self.log_test_metrics(metrics, model_name=model_name)

            if self.trainer_cfg.save_image:
                self.save_recon_imgs(
                    recon,
                    f"{model_name}/{filename}_{metrics['bpp']:.4f}_{metrics['psnr']:.2f}_{metrics['lpips']:.4f}.png",
                )

            torch.cuda.empty_cache()

    def configure_optimizers(self):
        opt_g = torch.optim.AdamW(
            [p for p in self.codec.parameters() if p.requires_grad],
            lr=self.trainer_cfg.lr_g,
        )
        if not self.use_gan:
            return opt_g

        opt_d = torch.optim.AdamW(
            self.disc.decoder.parameters(),
            lr=self.trainer_cfg.lr_d,
        )
        return opt_g, opt_d

    def state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        keep_keys = ("compressor", "lora", "time_emb_proj", "conv_in", "decoder")
        return {k: v for k, v in state_dict.items() if any(key in k for key in keep_keys)}