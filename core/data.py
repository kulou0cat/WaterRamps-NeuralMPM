from importlib.metadata import metadata

import h5py
import torch
from matplotlib.pyplot import axis
from torch import Tensor
from pathlib import Path
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from functools import partial
import torch.nn.functional as F


Low_Coords=(0.08,0.08)
High_Coords=(0.92,0.92)
DIM=2
Dt=0.0025

def load_scene(path: str | Path, frames: slice = slice(None)) -> dict[str, Tensor]:
    with h5py.File(path, "r") as f:
        particles=f["particles"][(frames)] #找到名为 particles 的数组，再从它的第一个维度选帧
        boundary=f["boundary"][(frames)] #读取后的数组，可以按 [帧数, 粒子数, 每个粒子的特征数] 来理解

        particles=torch.tensor(particles[...,:DIM],dtype=torch.float32) #保留所有帧、所有粒子的 x, y
        boundary=torch.tensor(boundary[...,:DIM],dtype=torch.float32)
        sim=torch.cat([boundary,particles],dim=1) #把已有张量沿指定维度接起来 拼接粒子行

        types=torch.cat(
            [
                torch.zeros(boundary.shape[1]), #`shape[0]` 是帧数，`shape[1]` 才是粒子数
                torch.ones(particles.shape[1]),
            ],
            dim=0 #一维数组只有dim=0
        )


        vel=sim[1:]-sim[:-1]
        sim=torch.cat((sim[1:],vel),dim=2)

        sim_data={
            "sim":sim,
            "types":types,
        }
        return sim_data

class WaterRampsDataset(Dataset):
    def __init__(
            self,
            scene_path: str|Path,
            steps_per_call:int=1, #一次预测m步
            autoregressive_steps:int=1, #自回归次数K
            skip_m_steps:bool=False,
    )->None:
        if steps_per_call<1 or autoregressive_steps<1:
            raise ValueError("预测步数和自回归次数都必须大于等于 1")

        scene=load_scene(scene_path)
        self.sim=scene["sim"]
        self.types=scene["types"]

        horizon=steps_per_call*autoregressive_steps #预测总步数
        max_t=self.sim.shape[0]-horizon #总帧数-预测总步数

        if max_t<=0:
            raise ValueError("轨迹太短，无法形成指定长度的预测窗口")

        stride=steps_per_call if skip_m_steps else 1
        self.indices=torch.arange(0,max_t,stride) #(起点, 终点, 步长)  生成等差数列张量，从 0 开始，每次加 stride，不包含 max_t

        self.target_indices=self.indices[:,None]+torch.arange(1,horizon+1)

    def __len__(self)->int: #统计数据集样本
        return self.indices.numel()  #number of elements

    def __getitem__(self,index:int)->tuple[Tensor,Tensor,Tensor]: #获取第index个样本
        state=self.sim[self.indices[index]] #[粒子数，4]
        targets=self.sim[self.target_indices[index]] #[horizon,粒子数，4]
        return state,targets,self.types  #(起始帧的粒子状态，未来多帧的标准答案，每个粒子是墙还是水)

def  load_buffer(
        scene_path: str|Path,
        batch_size:int=2,
        steps_per_call:int=1,
        autoregressive_steps:int=1,
        skip_m_steps:bool=False,
        shuffle:bool=False,
    )->DataLoader:
    dataset=WaterRampsDataset(
        scene_path=scene_path,
        steps_per_call=steps_per_call,
        autoregressive_steps=autoregressive_steps,
        skip_m_steps=skip_m_steps,
    )
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle)

class GridWindows(Dataset):
    def __init__(self, windows, grids):
        self.windows = windows
        self.grids = grids

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        state, target, types = self.windows[index]
        grid = self.grids[self.windows.indices[index]]
        return grid, state, target, types


def collate_grid_windows(batch, max_particles):
    grids, states, targets, types = zip(*batch)
    padding = [max_particles - len(t) for t in types]

    return (
        torch.stack(grids),
        torch.stack([F.pad(x, (0, 0, 0, n)) for x, n in zip(states, padding)]),
        torch.stack([F.pad(x, (0, 0, 0, n)) for x, n in zip(targets, padding)]),
        torch.stack([F.pad(t, (0, n)) for t, n in zip(types, padding)]),
    )


def load_training_buffer(paths, batch_size, m, k, build_grids):
    datasets = []

    for path in paths:
        windows = WaterRampsDataset(path, m, k, skip_m_steps=True)
        grids = build_grids(windows.sim, windows.types)
        datasets.append(GridWindows(windows, grids))

    max_particles = max(len(ds.windows.types) for ds in datasets)

    loader = DataLoader(
        ConcatDataset(datasets),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=partial(
            collate_grid_windows,
            max_particles=max_particles,
        ),
    )
    return loader, [ds.grids for ds in datasets]




