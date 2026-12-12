"""PointNet++ (PyG) segmentation models. Layer names match the original checkpoints."""

from __future__ import annotations

import math

import torch
from torch_geometric.nn import MLP, PointNetConv, fps, global_max_pool, knn_interpolate, radius


def random_sample(pos: torch.Tensor, batch: torch.Tensor, ratio: float) -> torch.Tensor:
    """Per-batch random subsampling: a fast stand-in for FPS on very large clouds."""
    out = []
    for b in torch.unique(batch):
        idx = torch.nonzero(batch == b, as_tuple=False).view(-1)
        k = max(1, int(math.ceil(idx.numel() * ratio)))
        out.append(idx[torch.randperm(idx.numel(), device=pos.device)[:k]])
    return torch.cat(out)


class SAModule(torch.nn.Module):
    # "fps" = exact farthest point sampling (training default; O(N*M), slow for >200k points)
    # "random" = random subsampling (inference on whole rooms; ~100x faster)
    sampler: str = "fps"

    def __init__(self, ratio: float, r: float, nn: torch.nn.Module):
        super().__init__()
        self.ratio = ratio
        self.r = r
        self.conv = PointNetConv(nn, add_self_loops=False)

    def forward(self, x, pos, batch):
        if self.sampler == "random":
            idx = random_sample(pos, batch, self.ratio)
        else:
            idx = fps(pos, batch, ratio=self.ratio)
        row, col = radius(pos, pos[idx], self.r, batch, batch[idx], max_num_neighbors=64)
        edge_index = torch.stack([col, row], dim=0)
        x_dst = None if x is None else x[idx]
        x = self.conv((x, x_dst), (pos, pos[idx]), edge_index)
        return x, pos[idx], batch[idx]


class GlobalSAModule(torch.nn.Module):
    def __init__(self, nn: torch.nn.Module):
        super().__init__()
        self.nn = nn

    def forward(self, x, pos, batch):
        x = self.nn(torch.cat([x, pos], dim=1))
        x = global_max_pool(x, batch)
        pos = pos.new_zeros((x.size(0), 3))
        batch = torch.arange(x.size(0), device=batch.device)
        return x, pos, batch


class FPModule(torch.nn.Module):
    def __init__(self, k: int, nn: torch.nn.Module):
        super().__init__()
        self.k = k
        self.nn = nn

    def forward(self, x, pos, batch, x_skip, pos_skip, batch_skip):
        x = knn_interpolate(x, pos, pos_skip, batch, batch_skip, k=self.k)
        if x_skip is not None:
            x = torch.cat([x, x_skip], dim=1)
        return self.nn(x), pos_skip, batch_skip


class PointNet2Seg(torch.nn.Module):
    """PointNet++ segmentation. ``in_features`` = 3 (normalized xyz) or 6 (rgb + normalized xyz)."""

    def __init__(self, num_classes: int = 13, in_features: int = 3):
        super().__init__()
        self.in_features = in_features
        self.sa1_module = SAModule(0.2, 0.2, MLP([3 + in_features, 64, 64, 128]))
        self.sa2_module = SAModule(0.25, 0.4, MLP([128 + 3, 128, 128, 256]))
        self.sa3_module = GlobalSAModule(MLP([256 + 3, 256, 512, 1024]))
        self.fp3_module = FPModule(1, MLP([1024 + 256, 256, 256]))
        self.fp2_module = FPModule(3, MLP([256 + 128, 256, 128]))
        self.fp1_module = FPModule(3, MLP([128 + in_features, 128, 128, 128]))
        self.mlp = MLP([128, 128, 128, num_classes], dropout=0.5, norm=None)
        # Unused heads kept so the original checkpoints load with strict=True.
        self.lin1 = torch.nn.Linear(128, 128)
        self.lin2 = torch.nn.Linear(128, 128)
        self.lin3 = torch.nn.Linear(128, num_classes)

    def set_sampler(self, sampler: str) -> None:
        for module in (self.sa1_module, self.sa2_module):
            module.sampler = sampler

    def forward(self, data):
        sa0 = (data.x, data.pos, data.batch)
        sa1 = self.sa1_module(*sa0)
        sa2 = self.sa2_module(*sa1)
        sa3 = self.sa3_module(*sa2)
        fp3 = self.fp3_module(*sa3, *sa2)
        fp2 = self.fp2_module(*fp3, *sa1)
        x, _, _ = self.fp1_module(*fp2, *sa0)
        return self.mlp(x).log_softmax(dim=-1)


def load_model(checkpoint_path: str, device: torch.device, num_classes: int = 13) -> PointNet2Seg:
    """Load a checkpoint, inferring 3- or 6-feature input from the first layer's shape."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    first = state["sa1_module.conv.local_nn.lins.0.weight"]
    in_features = first.shape[1] - 3
    model = PointNet2Seg(num_classes=num_classes, in_features=in_features).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
