"""A pixel-only player-relative model for the registered TH07 direction branches."""

import torch
from torch import nn
from torch.nn import functional as F


DIRECTIONS = 9
POSE_PIXELS = (384.0,448.0)
SURVIVAL_HORIZON = 160
FORCED_TICKS = 16
ADVANTAGE_SCALE_FLOOR = .08
MIXTURE_SCALE = .25


class RelativeMoveAdvantage(nn.Module):
    """Infer the pixel anchor and learn one shared attention/readout for every Move."""

    def __init__(self):
        super().__init__()
        self.visual=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
                                  nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),
                                  nn.Conv2d(24,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU())
        self.pose=nn.Conv2d(24,1,1)
        self.context=nn.Sequential(nn.Linear(24+2,24),nn.SiLU())
        self.direction=nn.Embedding(DIRECTIONS,12)
        self.query=nn.Linear(12,24,bias=False)
        self.advantage=nn.Sequential(nn.Linear(24+12,24),nn.SiLU(),nn.Linear(24,1))
        yy,xx=torch.meshgrid((torch.arange(14)+.5)/14,(torch.arange(12)+.5)/12,indexing="ij")
        self.register_buffer("locations",torch.stack((xx.flatten(),yy.flatten()),1))
        self.register_buffer("direction_ids",torch.arange(DIRECTIONS,dtype=torch.long))
        self.register_buffer("native_scale",torch.tensor(POSE_PIXELS))

    def forward(self,rgb):
        visual=self.visual(rgb.float().div(255))
        pose_logits=self.pose(visual).flatten(1)
        player=pose_logits.softmax(1)@self.locations
        relative=self.locations[None]-player[:,None]
        tokens=self.context(torch.cat((visual.flatten(2).transpose(1,2),relative),2))
        direction=self.direction(self.direction_ids)
        weights=(self.query(direction)[None]@tokens.transpose(1,2))*(24.**-.5)
        attended=weights.softmax(2)@tokens
        channel=direction[None].expand(rgb.size(0),-1,-1)
        score=self.advantage(torch.cat((attended,channel),2)).squeeze(2)
        return center_actions(score),player*self.native_scale,pose_logits


def center_actions(values):
    return values-values.mean(dim=-1,keepdim=True)


def standardized_actions(values,floor=ADVANTAGE_SCALE_FLOOR):
    centered=center_actions(values)
    std=centered.square().mean(dim=-1,keepdim=True).sqrt().clamp_min(floor)
    return centered/std


def movement_logits(parent_move,estimated_advantage,scale=MIXTURE_SCALE):
    """For the supported-mixture diagnostic, shift only Move by learned direction values."""
    return parent_move+scale*standardized_actions(estimated_advantage)


def predicted_outputs(root_logits, estimated_advantage):
    """Preserve the four a6e1 outputs in offline contract checks by reference."""
    move,focus,shoot,bomb,value=root_logits
    return movement_logits(move,estimated_advantage),focus,shoot,bomb,value


def supervised_loss(model,rgb,native_xy,target_survival,outcome_weights=None):
    advantage,xy,position_logits=model(rgb)
    target=center_actions(target_survival)
    if outcome_weights is None:
        value=F.smooth_l1_loss(advantage,target,beta=.10)
    else:
        by_anchor=F.smooth_l1_loss(advantage,target,beta=.10,reduction="none").mean(1)
        value=(by_anchor*outcome_weights).mean()
    normalized=native_xy/model.native_scale
    position=F.smooth_l1_loss(xy/model.native_scale,normalized,beta=.05)
    grid_scale=normalized.new_tensor([12.,14.])
    gaussian=-.5*((model.locations[None]-normalized[:,None])*grid_scale).square().sum(2)
    heat=-(gaussian.softmax(1)*position_logits.log_softmax(1)).sum(1).mean()
    return value+.5*position+.10*heat,(value,position,heat)
