import importlib
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import timm

from src.utils.constant import CACHE_DIR
from .DiffAugment_pytorch import DiffAugment

class DINOv2Reg(torch.nn.Module):

    def __init__(self, cv_type='adv'):
        super().__init__()

        self.cv_type = cv_type
        os.makedirs(CACHE_DIR, exist_ok=True)
        torch.hub.set_dir(CACHE_DIR)
        dinov2_local_path = os.environ.get("DINOV2_LOCAL_PATH")
        if dinov2_local_path:
            self.model = torch.hub.load(dinov2_local_path, 'dinov2_vitb14_reg', source='local')
        else:
            self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg', skip_validation=True)
        self.model.eval()
        self.model.requires_grad = False
        self.input_resolution = 224
        self.image_mean = torch.tensor([0.485, 0.456, 0.406])
        self.image_std = torch.tensor([0.229, 0.224, 0.225])

        self.model.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(
            self.model.pos_embed.data, [self.input_resolution // 14, self.input_resolution // 14],
        )
        
    def __call__(self, x):
        x = F.interpolate(x*0.5+0.5, size=(224, 224), mode='area')
        x = x - self.image_mean[:, None, None].to(x.device)
        x /= self.image_std[:, None, None].to(x.device)
        
        if 'conv_multi_level' in self.cv_type:
            x = self.model.get_intermediate_layers(x, n=8, reshape=True, return_class_token=True)
            x = [x[i] for i in [0, 4, -1]]
            x[0] = x[0][0]
            x[1] = x[1][0]
            x[2] = x[2][1]
        else:
            x = self.model(x)
            
        return x
    
class CVBackbone(torch.nn.Module):

    def __init__(self, cv_type, output_type, diffaug=False, device='cpu'):
        super().__init__(
        )
        cv_type = cv_type.split('+')
        output_type = output_type.split('+')

        self.cv_type = cv_type
        self.policy = ''
        if diffaug:
            self.policy = 'color,translation,cutout'
            
        self.models = nn.ModuleList()
        for cv_type_, output_type_ in zip(cv_type, output_type):
            print(f"{cv_type_=}")
            if cv_type_ == 'dinov2_reg':
                model = DINOv2Reg
            else:
                raise NotImplementedError(f"cv_type {cv_type_} is not implemented.")
                    
            cv_type_ = cv_type_ + '_' + output_type_
            model = model(cv_type=cv_type_).requires_grad_(False).to(device)
            self.models.append(model)

    def to(self, *args, **kwargs):
        for model in self.models:
            model = model.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def __call__(self, images):
        image_features = []
        for i, each in enumerate(self.models):
            image_features.append(each(DiffAugment(images, policy=self.policy)))
        return image_features
