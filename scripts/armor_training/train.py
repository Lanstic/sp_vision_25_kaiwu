"""Train a small marker detector with GPU-resident sampled frames and random crops."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from armor_paths import DATA_ROOT
from model import DIGITS, SCALE, STRIDE, Detector, grid
from torch.nn import functional as F

CROP = 128


def load_split(root, split, device):
    with (root / "labels.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["split"] == split and r["points"]]
    if not rows:
        raise ValueError(f"Missing samples for {split}")

    def read(row):
        frame = cv2.imread(str(root / row["path"]))
        return cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2RGB)

    images = torch.empty((len(rows), 360, 640, 3), device=device, dtype=torch.uint8)
    labels = np.full((len(rows), 2, 4, 2), -1000.0, np.float32)
    ids = []
    with ThreadPoolExecutor(6) as pool:
        for i, img in enumerate(pool.map(read, rows)):
            images[i].copy_(torch.from_numpy(img))
            row = rows[i]
            # Pixel centres in OpenCV are integer-valued. Use image-edge coordinates here.
            labels[i, : len(row["points"])] = (np.asarray(row["points"]) + 0.5) / 2
            ids.append([row["red"], DIGITS.index(row["number"])])
    print(split, len(rows), "frames", flush=True)
    return (
        images.permute(0, 3, 1, 2),
        torch.tensor(labels, device=device),
        torch.tensor(ids, device=device),
    )


def augment(data, indices, xy):
    images, points, ids = (item[indices] for item in data)
    b = len(indices)
    device = images.device

    def rand(*shape):
        return torch.rand(b, *shape, device=device)

    has_second = points[:, 1, 0, 0] > 0
    index = (has_second & (rand() < 0.5)).long()
    center = points[torch.arange(b, device=device), index].mean(1)
    size = xy.new_tensor([640.0, 360.0])
    center = torch.where(rand(1) < 0.18, rand(2) * size, center)
    dest = (0.18 + 0.64 * rand(2)) * CROP
    angle = (rand() - 0.5) * 0.32
    c, s = angle.cos(), angle.sin()
    rot = torch.stack((c, -s, s, c), 1).view(b, 2, 2)
    zoom = 0.75 + rand(1, 1).square() * 1.18
    zoom = zoom * (0.94 + 0.12 * rand(1, 2))
    coords = ((xy - dest[:, None]) / zoom) @ rot.transpose(1, 2) + center[:, None]
    samples = (2 * coords / size - 1).view(b, CROP, CROP, 2)
    crops = F.grid_sample(images.float(), samples, align_corners=False) / 255.0
    transformed = (points.view(b, -1, 2) - center[:, None]) @ rot * zoom + dest[:, None]
    transformed = transformed.view_as(points)
    transformed[:, 1].masked_fill_(~has_second[:, None, None], -1000.0)
    # Vary illumination, white balance, noise and the ratio of red to blue examples.
    swap = rand() < 0.35
    ids[:, 0] ^= swap.long()
    crops = torch.where(swap[:, None, None, None], crops.flip(1), crops)
    crops = crops * (0.64 + 0.74 * rand(1, 1, 1)) * (0.9 + 0.2 * rand(3, 1, 1))
    crops = crops + 0.12 * rand(1, 1, 1) - 0.05 + torch.randn_like(crops) * 0.016
    return crops.clamp_(0.0, 1.0), transformed, ids


def loss(pred, points, ids, cells):
    # Each object supervises nearby grid cells. Ignore the transition to background.
    rows = pred.float().flatten(2).transpose(1, 2)
    centers = points.mean(2)
    distance = ((centers[:, :, None] - cells) / STRIDE).square().sum(-1)
    d2, nearest = distance.min(1)
    positive = d2 < 0.64
    logits = rows[:, :, 8]
    p = logits.sigmoid()
    bg = (1 - torch.exp(-0.5 * d2)).pow(4)
    focal = torch.where(
        positive, (1 - p).square() * F.softplus(-logits), bg * p.square() * F.softplus(logits)
    )
    matched = points.flatten(2).gather(1, nearest[:, :, None].expand(-1, -1, 8))
    target = (matched - cells.repeat(1, 4)) / SCALE
    reg = F.smooth_l1_loss(rows[:, :, :8], target, beta=0.04, reduction="none").mean(2)

    def ce(logit, label):
        return F.cross_entropy(
            logit.transpose(1, 2), label[:, None].expand_as(d2), reduction="none"
        )

    cls = ce(rows[:, :, 9:11], ids[:, 0]) + ce(rows[:, :, 11:], ids[:, 1])
    return torch.stack(
        (focal.sum(), (reg * positive).sum(), (cls * positive).sum())
    ) / positive.sum().clamp_min(1)


@torch.no_grad()
def validate(net, data):
    net.eval()
    images, points, ids = data
    cells = grid(640, images.device)[: (360 // STRIDE) * (640 // STRIDE)]
    values = []
    for i in range(0, len(images), 12):
        pred = net(images[i : i + 12].float() / 255)
        values.append(loss(pred, points[i : i + 12], ids[i : i + 12], cells))
    return torch.stack(values).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(27)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    net = Detector().to(device=device, memory_format=torch.channels_last)
    train = load_split(args.root, "train", device)
    val = load_split(args.root, "val", device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.003,
        epochs=args.epochs,
        pct_start=0.08,
        steps_per_epoch=(len(train[0]) + args.batch - 1) // args.batch,
    )
    axis = torch.arange(CROP, device=device) + 0.5
    xy = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).view(1, -1, 2)
    cells = grid(CROP, device)
    weights = xy.new_tensor([1.0, 12.0, 0.6])
    best = float("inf")
    t0 = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        net.train()
        history = []
        for indices in torch.randperm(len(train[0]), device=device).split(args.batch):
            crops, points, ids = augment(train, indices, xy)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = net(crops.contiguous(memory_format=torch.channels_last))
            terms = loss(pred, points, ids, cells)
            (terms @ weights).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            schedule.step()
            history.append(terms.detach())
        val_loss = validate(net, val)
        value = float(val_loss @ weights)
        if not np.isfinite(value):
            raise ValueError("Nonfinite loss")
        if value < best:
            best = value
            torch.save({"epoch": epoch, "model": net.state_dict()}, args.root / "best.pt")
        print(
            f"{epoch:3d} {time.monotonic() - t0:5.1f}s",
            "train",
            torch.stack(history).mean(0).cpu().numpy(),
            "val",
            val_loss.cpu().numpy(),
            "best",
            round(best, 4),
            flush=True,
        )


if __name__ == "__main__":
    main()
