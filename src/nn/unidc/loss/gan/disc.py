import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from .blurpool import BlurPool
from .cv_losses import losses_list
from .cvmodel import CVBackbone


class MultiLevelDViT(nn.Module):
    def __init__(
        self,
        level=3,
        in_ch1=768,
        in_ch2=512,
        out_ch=256,
        num_classes=0,
        activation=nn.LeakyReLU(0.2, inplace=True),
        down=1,
    ):
        super().__init__()

        self.decoder = nn.ModuleList()
        self.level = level
        for _ in range(level - 1):
            self.decoder.append(
                nn.Sequential(
                    BlurPool(in_ch1, pad_type="zero", stride=1, pad_off=1) if down > 1 else nn.Identity(),
                    spectral_norm(
                        nn.Conv2d(
                            in_ch1,
                            out_ch,
                            kernel_size=3,
                            stride=2 if down > 1 else 1,
                            padding=1 if down == 1 else 0,
                        )
                    ),
                    activation,
                    BlurPool(out_ch, pad_type="zero", stride=1),
                    spectral_norm(nn.Conv2d(out_ch, 1, kernel_size=1, stride=2)),
                )
            )
        self.decoder.append(nn.Sequential(spectral_norm(nn.Linear(in_ch2, out_ch)), activation))
        self.out = spectral_norm(nn.Linear(out_ch, 1))
        self.embed = nn.Embedding(num_classes, out_ch) if num_classes > 0 else None

    def forward(self, x, c=None):
        final_pred = []
        for i in range(self.level - 1):
            final_pred.append(self.decoder[i](x[i]).squeeze(1))

        h = self.decoder[-1](x[-1].float())
        out = self.out(h)

        if self.embed is not None:
            out += torch.sum(self.embed(c) * h, 1, keepdim=True)

        final_pred.append(out)
        return final_pred


class Discriminator(nn.Module):
    def __init__(
        self,
        cv_type,
        output_type="conv_multi_level",
        loss_type="multilevel_sigmoid_s",
        diffaug=True,
        device="cpu",
        num_classes=0,
        activation=nn.LeakyReLU(0.2, inplace=True),
    ):
        super().__init__()

        self.cv_ensemble = CVBackbone(cv_type, output_type, diffaug=diffaug, device=device)
        self.loss_type = losses_list(loss_type=loss_type) if loss_type is not None else None
        self.num_models = len(self.cv_ensemble.models)

        self.decoder = nn.ModuleList()
        for cv_type_, output_type_ in zip(cv_type.split("+"), output_type.split("+")):
            if "dino" in cv_type_ and "conv_multi_level" in output_type_:
                self.decoder.append(
                    MultiLevelDViT(
                        level=3,
                        in_ch1=768,
                        in_ch2=768,
                        out_ch=128,
                        down=2,
                        num_classes=num_classes,
                        activation=activation,
                    )
                )
            else:
                raise NotImplementedError(
                    f"CV type {cv_type_} with output type {output_type_} is not supported."
                )

    def train(self, mode=True):
        self.cv_ensemble = self.cv_ensemble.train(False)
        self.decoder = self.decoder.train(mode)
        return self

    def forward(self, images, c=None, detach=False, **kwargs):
        if detach:
            with torch.no_grad():
                cv_feat = self.cv_ensemble(images)
        else:
            cv_feat = self.cv_ensemble(images)

        pred_mask = [self.decoder[i](x, c) for i, x in enumerate(cv_feat)]
        return self.loss_type(pred_mask, **kwargs)
