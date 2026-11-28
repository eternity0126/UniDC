import functools

import torch
import torch.nn as nn


class multilevel_loss(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.lossfn = nn.BCEWithLogitsLoss(reduction="none")
        self.alpha = alpha

    def forward(self, input, for_real=True, for_G=False):
        if for_G:
            for_real = True
        target = self.alpha * torch.tensor(1.0) if for_real else torch.tensor(0.0)

        loss = 0
        for each in input:
            target_ = target.expand_as(each).to(each.device)
            loss_ = self.lossfn(each, target_)
            if len(loss_.size()) > 2:
                loss_ = loss_.mean([1, 2]).reshape(-1, 1)
            loss += loss_
        return loss


loss_dict = {
    "multilevel_sigmoid": multilevel_loss,
    "multilevel_sigmoid_s": functools.partial(multilevel_loss, alpha=0.8),
}


class losses_list(nn.Module):
    def __init__(self, loss_type):
        super().__init__()
        self.losses = [loss_dict[each]() for each in loss_type.split("+")]

    def forward(self, input, **kwargs):
        return sum(self.losses[i](input[i], **kwargs) for i in range(len(self.losses)))
