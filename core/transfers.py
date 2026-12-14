from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_cluster import grid_cluster
from torch_scatter import scatter


def find_size(start, end, num_points):
    """沿用原版公式，计算网格单元的边长。"""
    if start == end:
        raise ValueError("Grid bounds must be different.")

    delta = abs(start - end)
    lower_bound = delta / num_points
    upper_bound = delta / (num_points - 1) if num_points != 1 else float("inf")
    return (lower_bound + upper_bound) / 2


def get_voxel_centers(size: Tensor, start: Tensor, end: Tensor) -> Tensor:
    """计算二维网格中每个单元的中心坐标。"""
    centers = [
        torch.arange(start[i] + size[i] / 2, end[i] + size[i] / 2, size[i])
        for i in range(len(size))
    ]
    return torch.stack(torch.meshgrid(*centers, indexing="ij"), dim=-1)


def p2g_cluster_batch(
    grid_coords: Tensor,
    positions: Tensor,
    features: Tensor,
    batch: Tensor,
    batch_size: int,
    size: Tensor,
    low: Tensor,
    high: Tensor,
    normalize: bool = False,
) -> list[Tensor]:
    """将一种粒子的特征按网格单元求和，或按格内粒子数取平均。"""
    grid_x, grid_y, _ = grid_coords.shape
    channels = features.shape[-1]
    last_batch = int(batch.max())

    # 把批次编号当作额外一维。同一位置、不同批次的粒子进入不同的格子。
    cluster_size = torch.cat((size, torch.tensor([1])))
    cluster_start = torch.cat((low, torch.tensor([0])))
    cluster_end = torch.cat((high, torch.tensor([last_batch])))
    voxel_ids = grid_cluster(
        torch.cat((positions, batch[:, None]), dim=-1),
        cluster_size,
        cluster_start,
        cluster_end,
    )
    if voxel_ids.min() < 0:
        raise ValueError("Particle has a negative grid cell index.")

    cells_per_grid = grid_x * grid_y
    total_cells = cells_per_grid * (last_batch + 1)
    sums = scatter(
        features, voxel_ids[:, None], dim=0, dim_size=total_cells, reduce="sum"
    )
    if normalize:
        counts = scatter(
            torch.ones(features.shape[0]), voxel_ids, dim=0, dim_size=total_cells
        )
        sums = sums / (counts[:, None] + 1e-10)

    # 每个批次取回自己的网格。没有这种粒子的批次用零填充。
    return [
        sums[i * cells_per_grid : (i + 1) * cells_per_grid].view(
            grid_x, grid_y, channels
        )
        if i in batch
        else torch.zeros(grid_x, grid_y, channels)
        for i in range(batch_size)
    ]


def create_grid_cluster_batch(
    grid_coords: Tensor,
    particle_pos: Tensor,
    particle_vel: Tensor,
    types: Tensor,
    num_types: int,
    interp_fn: Callable | None,
    low: Tensor,
    high: Tensor,
    size: Tensor,
    interaction_radius: float = 0.015,
) -> Tensor:
    """将二维粒子状态转成网格，位移通道在前，密度通道在后。"""
    # 保留原版入口的参数。当前格内聚合直接使用粒子特征。
    with torch.device(grid_coords.device):
        batch_size, _, dim = particle_pos.shape
        grid_shape = grid_coords.shape[:dim]
        num_parts = torch.zeros(batch_size, num_types, dtype=torch.int32)
        for b in range(batch_size):
            for t in range(num_types):
                num_parts[b, t] = (types[b] == t).sum()

        total_counts = num_parts.sum(dim=0).tolist()
        weights = [torch.zeros(count) for count in total_counts]
        batch_ids = [torch.zeros(count) for count in total_counts]
        positions = [torch.zeros(count, dim) for count in total_counts]
        velocities = [torch.zeros(count, dim) for count in total_counts]
        offsets = [0] * num_types

        density_grid = torch.zeros(batch_size, *grid_shape, num_types)
        velocity_grid = torch.zeros(batch_size, *grid_shape, (num_types - 1) * dim)

        # 按类型收集每个批次的粒子。WaterRamps 中 0 是边界，1 是水。
        for b in range(batch_size):
            for t in range(num_types):
                count = num_parts[b, t].item()
                if count == 0:
                    continue
                section = slice(offsets[t], offsets[t] + count)
                mask = types[b] == t
                weights[t][section] = torch.ones(count) / count
                batch_ids[t][section] = b
                positions[t][section] = particle_pos[b, mask]
                if t > 0:
                    velocities[t][section] = particle_vel[b, mask]
                offsets[t] += count

        for t, count in enumerate(total_counts):
            if count == 0:
                continue

            # 原版规则：边界密度按格平均，水粒子密度按格求和。
            density_grid[..., t : t + 1] = torch.stack(
                p2g_cluster_batch(
                    grid_coords, positions[t], weights[t][:, None], batch_ids[t],
                    batch_size, size, low, high, normalize=(t == 0),
                )
            )
            if t > 0:
                channels = slice(dim * (t - 1), dim * t)
                velocity_grid[..., channels] = torch.stack(
                    p2g_cluster_batch(
                        grid_coords, positions[t], velocities[t], batch_ids[t],
                        batch_size, size, low, high, normalize=True,
                    )
                )

        # WaterRamps 通道顺序：[Δx, Δy, 边界密度, 水粒子密度]。
        return torch.cat((velocity_grid, density_grid), dim=-1)


def g2p(grid: Tensor, coords: Tensor, low: Tensor, high: Tensor) -> Tensor:
    """在粒子坐标处双线性采样，返回 [B, N, C]。"""
    coords = (coords - low) / (high - low) * 2 - 1
    if grid.ndim == 3:
        grid = grid.unsqueeze(0)

    sampled = F.grid_sample(
        grid.permute(0, 3, 1, 2).real,
        coords[:, :, None, :].real,
        mode="bilinear",
        align_corners=False,
        padding_mode="zeros",
    )

    # [B, C, N, 1] → [B, N, C]，只移除末尾的采样维。
    return sampled.squeeze(-1).transpose(1, 2).real


p2g = create_grid_cluster_batch