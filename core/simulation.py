import torch
from torch import Tensor
from data import DIM,High_Coords,Low_Coords
from transfers import create_grid_cluster_batch,find_size,g2p,get_voxel_centers

def advance_one_step(
        grid_displacement: Tensor,
        positions: Tensor,
        types: Tensor,
        low: Tensor,
        high: Tensor,
)->tuple[Tensor,Tensor]:
    particle_displacement=g2p(grid_displacement,positions,low,high)
    particle_displacement=torch.where(
        (types==1).unsqueeze(-1),particle_displacement,0.0
    )
    return positions+particle_displacement,particle_displacement

def advance_bundle(
        grid_displacements: Tensor,
        state:Tensor,
        types:Tensor,
        grid_coords: Tensor,
        low: Tensor,
        high: Tensor,
        size: Tensor,
)->tuple[Tensor,Tensor]:
    positions=state[...,:DIM]
    position_history=[]
    displacement_history=[]

    # [B, H, W, m, 2] → 依次取出 m 个 [B, H, W, 2] 的网格。
    for grid_displacement in grid_displacements.unbind(dim=3):
        positions,displacement=advance_one_step(
            grid_displacement,positions,types,low,high
        )
        position_history.append(positions)
        displacement_history.append(displacement)

    particle_positions=torch.stack(position_history,dim=1).clamp(min=low,max=high)
    particle_displacements=torch.stack(displacement_history,dim=1)

    next_grid=create_grid_cluster_batch(
        grid_coords,
        particle_positions[:,-1],
        particle_displacements[:,-1],
        types,
        2,
        None,
        low,
        high,
        size,
    )

    particle_states=torch.cat((particle_positions,particle_displacements),dim=-1)
    return particle_states,next_grid

def rollout(
        model,
        initial_state: Tensor,
        types: Tensor,
        num_calls:int,
        grid_size:tuple[int,int]=(64,64),
        gmean:Tensor|None=None,
        gstd:Tensor|None=None,
        initial_grid: Tensor | None = None
)->tuple[Tensor,Tensor,Tensor]:
    # 从 [B, N, 4] 的初始状态连续调用模型 num_calls 次
    if num_calls<1:
        raise ValueError("调用次数必须大于等于1")
    if((gmean is None)!=(gstd is None)):
        raise ValueError("gmean和gstd必须同时传入")

    low=initial_state.new_tensor(Low_Coords)
    high=initial_state.new_tensor(High_Coords)
    size=torch.stack(
        [find_size(low[i],high[i],grid_size[i]) for i in range(DIM)]
    )
    with torch.device(initial_state.device):
        grid_coords=get_voxel_centers(size,low,high)

    state=initial_state
    if initial_grid is None:
        input_grid=create_grid_cluster_batch(
            grid_coords,state[...,:DIM],state[...,DIM:],types,
            2,None,low,high,size
        )
    else:
        input_grid=initial_grid

    if gmean is None:
        gmean=input_grid.new_zeros((1,1,1,4))
        gstd=input_grid.new_ones((1,1,1,4))
    else:
        gmean=gmean.to(input_grid).reshape(1,1,1,4)
        gstd=gstd.to(input_grid).reshape(1,1,1,4)
        gstd=torch.where(gstd==0,1.0,gstd)

    displacement_mean=gmean[...,:DIM].unsqueeze(-2)
    displacement_std=gstd[...,:DIM].unsqueeze(-2)

    grid_history=[]
    particle_history=[]
    next_grid_history=[]

    for _ in range(num_calls):
        grid_preds=model((input_grid-gmean)/gstd)
        grid_displacements=grid_preds*displacement_std+displacement_mean

        bundle,input_grid=advance_bundle(
            grid_displacements,state,types,grid_coords,low,high,size
        )
        state=bundle[:,-1]

        grid_history.append(grid_preds.permute(0,3,1,2,4))
        particle_history.append(bundle)
        next_grid_history.append(input_grid)

    return (
        torch.cat(grid_history,dim=1),
        torch.cat(particle_history,dim=1),
        torch.stack(next_grid_history,dim=1),
    )