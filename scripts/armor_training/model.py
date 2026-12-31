"""Dense four-corner detector. Deployment matches tasks/auto_aim/yolos/yolov5.cpp."""

import torch
from torch import nn
from torch.nn import functional as F

STRIDE = 4
SCALE = 16.0
DIGITS = (1, 3, 4, 7)


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            conv(3, 24, 2), conv(24, 32), conv(32, 48, 2), conv(48, 48), conv(48, 48)
        )
        self.context = nn.Sequential(
            conv(48, 64, 2), conv(64, 64), conv(64, 64), conv(64, 48), nn.Upsample(scale_factor=2)
        )
        self.fuse = nn.Sequential(conv(96, 64), conv(64, 64))
        self.pose = nn.Sequential(conv(64, 48), nn.Conv2d(48, 9, 1))
        self.identify = nn.Sequential(conv(64, 48), nn.Conv2d(48, 6, 1))
        nn.init.constant_(self.pose[-1].bias[8], -4.0)

    def forward(self, x):
        local = self.local(x)
        feat = self.fuse(torch.cat((local, self.context(local)), 1))
        return torch.cat((self.pose(feat), self.identify(feat)), 1)


def grid(size, device):
    axis = (torch.arange(size // STRIDE, device=device) + 0.5) * STRIDE
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x, y), -1).view(-1, 2)


class Deploy(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("centers", grid(640, "cpu").repeat(1, 4))

    def forward(self, rgb):
        pred = self.net(rgb)
        scores = pred[:, 8:9]
        # One candidate per local maximum before the existing C++ NMS.
        scores = torch.where(scores == F.max_pool2d(scores, 3, 1, 1), scores, -100.0)
        rows = pred.flatten(2).transpose(1, 2)
        points = rows[:, :, :8] * SCALE + self.centers
        absent = torch.full_like(rows[:, :, :1], -100.0)
        # Number logit zero is sentry (7). C++ turns TL BL BR TR into TL TR BR BL.
        d1, d3, d4, d7 = rows[:, :, 11:].split(1, dim=2)
        return torch.cat(
            (
                points,
                scores.flatten(2).transpose(1, 2),
                rows[:, :, 9:11],
                absent,
                absent,
                d7,
                d1,
                absent,
                d3,
                d4,
                absent,
                absent,
                absent,
                absent,
            ),
            2,
        )
