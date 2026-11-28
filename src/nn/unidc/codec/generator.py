import torch, logging
import torch.nn as nn
from diffusers import AutoencoderKL
from .unet import UNet2DConditionModelPruned
from src.utils.constant import CACHE_DIR
from peft import LoraConfig
from diffusers.models.autoencoders.vae import Decoder


class Generator(nn.Module):
    def __init__(
        self,
        lora_rank: int,
        attn_prune_resolution = [8],
        finetune_decoder: bool = False,
        enable_gradient_checkpointing: bool = False,
        model_name: str = "stabilityai/sd-turbo",
        cache_dir: str = CACHE_DIR,
    ):
        super().__init__()

        vae = AutoencoderKL.from_pretrained(
            model_name,
            subfolder="vae",
            cache_dir=cache_dir,
        )
        self.scaling_factor = vae.config.scaling_factor

        ckpt_halfdecoder = torch.load(f"{cache_dir}/halfDecoder/halfDecoder.ckpt", weights_only=False, map_location="cpu")
        decoder = Decoder(
            in_channels=4,
            out_channels=3,
            up_block_types=["UpDecoderBlock2D" for _ in range(4)],
            block_out_channels=[64, 128, 256, 256],
            layers_per_block=2, 
            norm_num_groups=32, 
            act_fn="silu", 
            norm_type="group", 
            mid_block_add_attention=True
        )
        decoder_ckpt = {}
        for k, v in ckpt_halfdecoder["state_dict"].items():
            if "decoder" in k:
                new_k = k.replace("decoder.", "")
                decoder_ckpt[new_k] = v
        decoder.load_state_dict(decoder_ckpt, strict=False)

        self.decoder = nn.Sequential(
            vae.post_quant_conv,
            decoder
        )
        self.decoder.requires_grad_(False)
        del vae

        if finetune_decoder:
            self.decoder.requires_grad_(True)

        self.backbone = UNet2DConditionModelPruned.from_pretrained(
            model_name,
            attn_prune_resolution=attn_prune_resolution,
            lora_config=LoraConfig(
                r=lora_rank,
                init_lora_weights="gaussian",
                target_modules=[
                    "to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_shortcut", "conv_out",
                    "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj"
                ],
            ),
            subfolder="unet",
            cache_dir=cache_dir,
        )

        if enable_gradient_checkpointing:
            self.backbone.enable_gradient_checkpointing()
        params = sum(p.numel() for p in self.parameters())
        logging.info(f"Generator params: {params / 1e6:.2f} M")

    
    def forward(self, x_t, condition, emb):
        model_pred = self.backbone(condition, emb)
        denoised_latent = x_t - model_pred
        x_hat = self.decoder(denoised_latent / self.scaling_factor)
        return x_hat