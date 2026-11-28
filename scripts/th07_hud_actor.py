"""A vision-only stock HUD adapter for the existing four-head TH07 camera actor."""

import torch
from torch import nn

from scripts.train_full_resolution_camera_ppo import CameraActorCritic, CameraPolicy
from scripts.train_portable_full_sft import WIDTHS


HUD_SHAPE = (3, 16, 64)
STOCK_CLASSES = 9


class HudActorCritic(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.parent = CameraActorCritic(CameraPolicy())
        self.parent.load_state_dict(parent.state_dict())
        self.hud = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 8)), nn.Flatten(), nn.Linear(16 * 2 * 8, 32), nn.SiLU(),
        )
        self.stock_classifier = nn.Linear(32, 2 * STOCK_CLASSES)
        self.fusion = nn.Sequential(
            nn.Linear(128 + 32, 64), nn.SiLU(), nn.Linear(64, sum(WIDTHS) + 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def decode_inventory(self, hud_rgb):
        return self.stock_classifier(self.hud(hud_rgb)).reshape(-1, 2, STOCK_CLASSES)

    def forward(self, playfield, hud_rgb):
        camera = self.parent.camera
        field_features = camera.policy[:-1](camera.spatial(playfield))
        base = torch.cat((camera.policy[-1](field_features), self.parent.value(field_features)), 1)
        residual = self.fusion(torch.cat((field_features, self.hud(hud_rgb)), 1))
        return (base + residual).split((*WIDTHS, 1), 1)
