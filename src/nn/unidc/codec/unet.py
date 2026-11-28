import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel
from diffusers.models.resnet import ResnetBlock2D
from diffusers.models.unets.unet_2d_blocks import CrossAttnDownBlock2D, CrossAttnUpBlock2D
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.transformers.transformer_2d import Transformer2DModel
from .block import DEFAULT_EMBED_DIM
from typing import Dict, Any, Optional, Tuple


def ff_only_fwd(
    self,
    hidden_states: torch.Tensor,
    *args,
    **kwargs
) -> torch.Tensor:
    # 4. Feed-forward
    norm_hidden_states = self.norm3(hidden_states)
    ff_output = self.ff(norm_hidden_states)

    hidden_states = ff_output + hidden_states
    return hidden_states

class UNet2DConditionModelPruned(UNet2DConditionModel):
    def forward(self,
        sample: torch.Tensor,
        emb: torch.Tensor,
    ) -> torch.Tensor:
        # 1. pre-process
        sample = self.conv_in(sample)
        
        # 2. down
        down_block_res_samples = (sample,)
        for i, downsample_block in enumerate(self.down_blocks):
            sample, res_samples = downsample_block(hidden_states=sample, temb=emb)
            down_block_res_samples += res_samples

        # 3. up
        for i, upsample_block in enumerate(self.up_blocks):
            res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(upsample_block.resnets)]
            sample = upsample_block(
                hidden_states=sample,
                temb=emb,
                res_hidden_states_tuple=res_samples,
            )


        # 4. post-process
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample)

        return sample
    
    @classmethod
    def from_pretrained(
        cls, 
        pretrained_model_name_or_path,
        lora_config,
        attn_prune_resolution,
        **kwargs
    ):
        base_unet = UNet2DConditionModel.from_pretrained(pretrained_model_name_or_path, **kwargs)
        unet = cls(**base_unet.config)
        
        unet.load_state_dict(base_unet.state_dict(), strict=False)
        unet.requires_grad_(False)

        # remove cross attention
        def BasicTransformerBlock_remove_cross_attn(module):
            if isinstance(module, BasicTransformerBlock):
                module.attn2 = None
                module.norm2 = None
        unet.apply(BasicTransformerBlock_remove_cross_attn)

        def BasicTransformerBlock_remove_self_attn(module):
            if isinstance(module, BasicTransformerBlock):
                module.attn1 = None
                module.norm1 = None
                module.forward = ff_only_fwd.__get__(module, BasicTransformerBlock)

        # remove self attention in the first down block and the last up block
        if 8 in attn_prune_resolution:
            unet.down_blocks[0].apply(BasicTransformerBlock_remove_self_attn)
            unet.up_blocks[-1].apply(BasicTransformerBlock_remove_self_attn)
        
        if 16 in attn_prune_resolution:
            unet.down_blocks[1].apply(BasicTransformerBlock_remove_self_attn)
            unet.up_blocks[-2].apply(BasicTransformerBlock_remove_self_attn)

        if 32 in attn_prune_resolution:
            unet.down_blocks[2].apply(BasicTransformerBlock_remove_self_attn)
            unet.up_blocks[-3].apply(BasicTransformerBlock_remove_self_attn)

        # remove time embedding
        del unet.time_embedding, unet.time_proj
    
        unet.mid_block = None
        unet.down_blocks = unet.down_blocks[:-1]
        resnets = unet.down_blocks[-1].resnets[:-1]
        attentions = unet.down_blocks[-1].attentions[:-1]
        unet.down_blocks[-1].downsamplers = None
        unet.down_blocks[-1].resnets = resnets
        unet.down_blocks[-1].attentions = attentions

        unet.up_blocks = unet.up_blocks[1:]
        resnets = unet.up_blocks[0].resnets[-2:]
        attentions = unet.up_blocks[0].attentions[-2:]
        unet.up_blocks[0].resnets = resnets
        unet.up_blocks[0].attentions = attentions

        # add LoRA
        unet.add_adapter(lora_config, adapter_name="lora")

        def ResnetBlock2D_remove_time_emb(module):
            if isinstance(module, ResnetBlock2D):
                out_features = module.time_emb_proj.out_features
                module.time_emb_proj = nn.Linear(DEFAULT_EMBED_DIM, out_features)
                module.time_emb_proj.requires_grad_(True)
        unet.apply(ResnetBlock2D_remove_time_emb)

        unet.conv_in = nn.Conv2d(320, 320, 3, 1, 1)
        unet.conv_in.requires_grad_(True)

        return unet