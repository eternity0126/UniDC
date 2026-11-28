import torch, logging
import torch.nn as nn
from src.core.entropy_models import GaussianConditional, EntropyBottleneck
from src.core.models import CompressionModel, get_scale_table
from src.core.ops import quantize_ste as ste_round
from src.ans import BufferedRansEncoder, RansDecoder
from torch import Tensor
from diffusers.models.embeddings import Timesteps
from .block import *
from functools import partial

class Compressor(CompressionModel):
    def __init__(
        self,
        bottleneck_channels: int = 32,
        channels: int = 128,
        N: int = None,
    ) -> None:
        super().__init__()

        self.lmb_pos_emb = Timesteps(num_channels=DEFAULT_EMBED_DIM, flip_sin_to_cos=False, downscale_freq_shift=0)
        self.embedder = nn.Sequential(
            nn.Linear(DEFAULT_EMBED_DIM, DEFAULT_EMBED_DIM),
            nn.SiLU(),
            nn.Linear(DEFAULT_EMBED_DIM, DEFAULT_EMBED_DIM),
        )

        M = bottleneck_channels
        self.M = M
        if N is None:
            N = M // 2

        self.N = N

        block = partial(ConvNext)
        downsample = partial(Downsample)
        upsample = partial(Upsample)

        self.g_a = Wrapper(
            downsample(3, channels),
            block(channels),
            downsample(channels, channels),
            block(channels),
            downsample(channels, channels),
            block(channels),
            downsample(channels, channels),
            block(channels),
            conv1x1(channels, M)
        )
        
        self.g_s = Wrapper(
            conv1x1(M, channels),
            block(channels),
            upsample(channels, 324),
            block(324),
        )
    
        self.h_a = Wrapper(
            block(M),
            downsample(M, N),
            block(N),
            downsample(N, N)
        )
        self.h_s = Wrapper(
            upsample(N, N),
            block(N),
            upsample(N, M),
            block(M),
        )
        
        context_dim = M * 2
        self.g_c = Wrapper(
            *[block(context_dim) for _ in range(4)],
        )

        self.adapter_in = nn.ModuleList([Adapter(in_ch=M, out_ch=context_dim) for i in range(4)])
        self.adapter_out = nn.ModuleList([Adapter(in_ch=context_dim, out_ch=M * 2) for i in range(4)])

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)
        self.masks = {}
        
        params = sum(p.numel() for p in self.parameters())
        logging.info(f"Total codec params: {params / 1e6:.2f} M")

    def forward(self, x: Tensor, lmb: Tensor):
        lmb = self.process_lmb(lmb, x.device)

        lmb_pos_emb = self.lmb_pos_emb(torch.log(lmb))
        emb = self.embedder(lmb_pos_emb)
        
        y = self.g_a(x, emb)
        z = self.h_a(y, emb)

        z_hat, z_likelihoods = self.entropy_bottleneck(z)

        B, C, H, W = y.shape
        mask_0, mask_1, mask_2, mask_3 = self.get_mask_four_parts(B, C, H, W, device=y.device)

        base = self.h_s(z_hat, emb)
        means_0_supp, scales_0_supp = self.adapter_out[0](self.g_c(self.adapter_in[0](base), emb)).chunk(2, 1)
        means_0 = means_0_supp * mask_0
        scales_0 = scales_0_supp * mask_0
        y_0 = y * mask_0
        y_hat_0 = ste_round(y_0 - means_0) + means_0

        base = base * (1 - mask_0) + y_hat_0
        means_1_supp, scales_1_supp = self.adapter_out[1](self.g_c(self.adapter_in[1](base), emb)).chunk(2, 1)
        means_1 = means_1_supp * mask_1
        scales_1 = scales_1_supp * mask_1
        y_1 = y * mask_1
        y_hat_1 = ste_round(y_1 - means_1) + means_1

        base = base * (1 - mask_1) + y_hat_1
        means_2_supp, scales_2_supp = self.adapter_out[2](self.g_c(self.adapter_in[2](base), emb)).chunk(2, 1)
        means_2 = means_2_supp * mask_2
        scales_2 = scales_2_supp * mask_2
        y_2 = y * mask_2
        y_hat_2 = ste_round(y_2 - means_2) + means_2

        base = base * (1 - mask_2) + y_hat_2
        means_3_supp, scales_3_supp = self.adapter_out[3](self.g_c(self.adapter_in[3](base), emb)).chunk(2, 1)
        means_3 = means_3_supp * mask_3
        scales_3 = scales_3_supp * mask_3
        y_3 = y * mask_3
        y_hat_3 = ste_round(y_3 - means_3) + means_3

        scales_all = scales_0 + scales_1 + scales_2 + scales_3
        means_all = means_0 + means_1 + means_2 + means_3
        y_hat = base * (1 - mask_3) + y_hat_3

        _, y_likelihoods = self.gaussian_conditional(y, scales_all, means_all)
        x_t, condition = self.g_s(y_hat, emb).split((4, 320), dim=1)

        return {
            "x_t": x_t,
            "condition": condition,
            "likelihoods": {
                "y": y_likelihoods,
                "z": z_likelihoods,
            },
            "emb": emb,
        }
    

    def process_lmb(self, lmb, device):
        if isinstance(lmb, float) or isinstance(lmb, int):
            lmb = torch.tensor([float(lmb)], device=device)
        elif isinstance(lmb, Tensor):
            lmb = lmb.to(device)
        else:
            raise ValueError("lmb should be None, float, int or Tensor")
        return lmb
    
    

    def get_mask_four_parts(self, batch, channel, height, width, device='cuda'):
        curr_mask_str = f"{batch}_{channel}x{width}x{height}"
        if curr_mask_str not in self.masks:
            micro_m0 = torch.tensor(((1., 0), (0, 0)), device=device)
            m0 = micro_m0.repeat((height + 1) // 2, (width + 1) // 2)
            m0 = m0[:height, :width]
            m0 = torch.unsqueeze(m0, 0)
            m0 = torch.unsqueeze(m0, 0)

            micro_m1 = torch.tensor(((0, 1.), (0, 0)), device=device)
            m1 = micro_m1.repeat((height + 1) // 2, (width + 1) // 2)
            m1 = m1[:height, :width]
            m1 = torch.unsqueeze(m1, 0)
            m1 = torch.unsqueeze(m1, 0)

            micro_m2 = torch.tensor(((0, 0), (1., 0)), device=device)
            m2 = micro_m2.repeat((height + 1) // 2, (width + 1) // 2)
            m2 = m2[:height, :width]
            m2 = torch.unsqueeze(m2, 0)
            m2 = torch.unsqueeze(m2, 0)

            micro_m3 = torch.tensor(((0, 0), (0, 1.)), device=device)
            m3 = micro_m3.repeat((height + 1) // 2, (width + 1) // 2)
            m3 = m3[:height, :width]
            m3 = torch.unsqueeze(m3, 0)
            m3 = torch.unsqueeze(m3, 0)

            m = torch.ones((batch, channel // 4, height, width), device=device)
            mask_0 = torch.cat((m * m0, m * m1, m * m2, m * m3), dim=1)
            mask_1 = torch.cat((m * m3, m * m2, m * m1, m * m0), dim=1)
            mask_2 = torch.cat((m * m2, m * m3, m * m0, m * m1), dim=1)
            mask_3 = torch.cat((m * m1, m * m0, m * m3, m * m2), dim=1)
            self.masks[curr_mask_str] = [mask_0, mask_1, mask_2, mask_3]
        return self.masks[curr_mask_str]
    
    
    def squeeze_with_mask(self, latent, mask):
        # Split latent along the channel dim into 4 groups
        latent_group_1, latent_group_2, latent_group_3, latent_group_4 = latent.chunk(4, 1)
        mask_group_1, mask_group_2, mask_group_3, mask_group_4 = mask.chunk(4, 1)
        latent_sequeeze = latent_group_1 * mask_group_1 + latent_group_2 * mask_group_2 + latent_group_3 * mask_group_3 + latent_group_4 * mask_group_4
        return latent_sequeeze
    
    def unsqueeze_with_mask(self, latent_sequeeze, mask):
        mask_group_1, mask_group_2, mask_group_3, mask_group_4 = mask.chunk(4, 1)
        latent = torch.cat((latent_sequeeze * mask_group_1, latent_sequeeze * mask_group_2, latent_sequeeze * mask_group_3, latent_sequeeze * mask_group_4), dim=1)
        return latent
    
    
    def compress_group_with_mask(self, latent, scales, means, mask, symbols_list, indexes_list):
        latent_squeeze = self.squeeze_with_mask(latent, mask)
        scales_squeeze = self.squeeze_with_mask(scales, mask)
        means_squeeze = self.squeeze_with_mask(means, mask)
        indexes = self.gaussian_conditional.build_indexes(scales_squeeze)
        
        latent_squeeze_hat = self.gaussian_conditional.quantize(
            latent_squeeze, "symbols", means_squeeze
        )
        
        symbols_list.extend(latent_squeeze_hat.reshape(-1).tolist())
        indexes_list.extend(indexes.reshape(-1).tolist())
        
        latent_hat = self.unsqueeze_with_mask(latent_squeeze_hat + means_squeeze, mask)
        return latent_hat
    
    def decompress_group_with_mask(self, scales, means, mask, decoder, cdf, cdf_lengths, offsets):
        scales_squeeze = self.squeeze_with_mask(scales, mask)
        means_squeeze = self.squeeze_with_mask(means, mask)
        indexes =self.gaussian_conditional.build_indexes(scales_squeeze)
        latent_squeeze_hat = decoder.decode_stream(indexes.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
        latent_squeeze_hat = torch.Tensor(latent_squeeze_hat).reshape(scales_squeeze.shape).to(scales.device)
        latent_hat = self.unsqueeze_with_mask(latent_squeeze_hat + means_squeeze, mask)
        return latent_hat

    def compress(self, x: Tensor, lmb):
        lmb = self.process_lmb(lmb, x.device)
        
        lmb_pos_emb = self.lmb_pos_emb(torch.log(lmb))
        lmb_emb = self.embedder(lmb_pos_emb)

        y = self.g_a(x, lmb_emb)
        z = self.h_a(y, lmb_emb)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        encoder = BufferedRansEncoder()
        symbols_list = []
        indexes_list = []
        y_strings = []

        B, C, H, W = y.shape
        mask_0, mask_1, mask_2, mask_3 = self.get_mask_four_parts(B, C, H, W, device=y.device)

        base = self.h_s(z_hat, lmb_emb)
        means_0_supp, scales_0_supp = self.adapter_out[0](self.g_c(self.adapter_in[0](base), lmb_emb)).chunk(2, 1)
        y_hat_0 = self.compress_group_with_mask(y, scales_0_supp, means_0_supp, mask_0, symbols_list, indexes_list)

        base = base * (1 - mask_0) + y_hat_0
        means_1_supp, scales_1_supp = self.adapter_out[1](self.g_c(self.adapter_in[1](base), lmb_emb)).chunk(2, 1)
        y_hat_1 = self.compress_group_with_mask(y, scales_1_supp, means_1_supp, mask_1, symbols_list, indexes_list)

        base = base * (1 - mask_1) + y_hat_1
        means_2_supp, scales_2_supp = self.adapter_out[2](self.g_c(self.adapter_in[2](base), lmb_emb)).chunk(2, 1)
        y_hat_2 = self.compress_group_with_mask(y, scales_2_supp, means_2_supp, mask_2, symbols_list, indexes_list)

        base = base * (1 - mask_2) + y_hat_2
        means_3_supp, scales_3_supp = self.adapter_out[3](self.g_c(self.adapter_in[3](base), lmb_emb)).chunk(2, 1)
        y_hat_3 = self.compress_group_with_mask(y, scales_3_supp, means_3_supp, mask_3, symbols_list, indexes_list)

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        y_string = encoder.flush()
        y_strings.append(y_string)

        return {
            "strings": [y_strings, z_strings],
            "shape": z.size()[-2:],
            "lmb": lmb,
        }

    def decompress(self, strings, shape, lmb):
        device = next(self.parameters()).device
        lmb = self.process_lmb(lmb, device)
        
        lmb_pos_emb = self.lmb_pos_emb(torch.log(lmb))
        lmb_emb = self.embedder(lmb_pos_emb)

        y_strings = strings[0][0]
        z_strings = strings[1]
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        decoder = RansDecoder()
        decoder.set_stream(y_strings)

        B, C, H, W = z_hat.shape
        mask_0, mask_1, mask_2, mask_3 = self.get_mask_four_parts(B, self.M, H * 4, W * 4, device=z_hat.device)

        base = self.h_s(z_hat, lmb_emb)
        means_0_supp, scales_0_supp = self.adapter_out[0](self.g_c(self.adapter_in[0](base), lmb_emb)).chunk(2, 1)
        y_hat_0 = self.decompress_group_with_mask(scales_0_supp, means_0_supp, mask_0, decoder, cdf, cdf_lengths, offsets)

        base = base * (1 - mask_0) + y_hat_0
        means_1_supp, scales_1_supp = self.adapter_out[1](self.g_c(self.adapter_in[1](base), lmb_emb)).chunk(2, 1)
        y_hat_1 = self.decompress_group_with_mask(scales_1_supp, means_1_supp, mask_1, decoder, cdf, cdf_lengths, offsets)

        base = base * (1 - mask_1) + y_hat_1
        means_2_supp, scales_2_supp = self.adapter_out[2](self.g_c(self.adapter_in[2](base), lmb_emb)).chunk(2, 1)
        y_hat_2 = self.decompress_group_with_mask(scales_2_supp, means_2_supp, mask_2, decoder, cdf, cdf_lengths, offsets)

        base = base * (1 - mask_2) + y_hat_2
        means_3_supp, scales_3_supp = self.adapter_out[3](self.g_c(self.adapter_in[3](base), lmb_emb)).chunk(2, 1)
        y_hat_3 = self.decompress_group_with_mask(scales_3_supp, means_3_supp, mask_3, decoder, cdf, cdf_lengths, offsets)

        y_hat = y_hat_0 + y_hat_1 + y_hat_2 + y_hat_3

        scales = scales_0_supp * mask_0 + scales_1_supp * mask_1 + scales_2_supp * mask_2 + scales_3_supp * mask_3

        x_t, condition = self.g_s(y_hat, lmb_emb).split((4, 320), dim=1)
        
        return {
            "x_t": x_t,
            "condition": condition,
            "emb": lmb_emb,
        }
    
    def update(self, scale_table=None, force=False):
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= super().update(force=force)
        return updated