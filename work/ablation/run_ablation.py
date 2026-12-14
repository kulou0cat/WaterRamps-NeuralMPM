"""Evaluate WaterRamps in the local neuralmpm environment. Run from the experiment folder."""
from pathlib import Path
import sys, os, csv, json, time, hashlib
here=Path(__file__).resolve().parent

import ac_eval as ac
from ac_eval import torch,np,load_scene,ROOT,RUNS,ORIG,Low_Coords,High_Coords
from transfers import find_size,get_voxel_centers,create_grid_cluster_batch
import argparse
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--first',type=int,default=80)
p.add_argument('--last',type=int,default=89)
p.add_argument('--g3',type=Path,default=RUNS/'G3')
p.add_argument('--dev',default='cuda')
p.add_argument('--save',action='store_true')
a=p.parse_args()
out=a.out; out.mkdir(parents=True,exist_ok=False)
torch.manual_seed(42);torch.set_num_threads(4)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
device=a.dev
models={g:ac.read_model(g,device,a.g3) for g in ['G0','G1','G2','G3']}
for g,(_,mu,sd) in models.items():
    print(g,'4680 steps, normalization max difference vs G0:',float((mu-models['G0'][1]).abs().max()),float((sd-models['G0'][2]).abs().max()),flush=True)
    assert torch.isfinite(mu).all() and (sd>0).all()
def hashf(path): return hashlib.sha256(path.read_bytes()).hexdigest()
ckpts=[ORIG/'best.ckpt',RUNS/'G1/training_state.pt',RUNS/'G2/training_state.pt',a.g3/'training_state.pt']
scenes=range(a.first,a.last+1)
info={'device':torch.cuda.get_device_name() if device=='cuda' else 'cpu','torch':str(torch.__version__),'dt':ac.Dt,'args':vars(a),
      'ckpts':{g:[str(path),hashf(path)] for g,path in zip(models,ckpts)},
      'source':{s:hashf(ROOT/s) for s in ['model.py','simulation.py','transfers.py','train.py','data.py']}}
(out/'settings.json').write_text(json.dumps(info,default=str,indent=2,ensure_ascii=False),encoding='utf8')
@torch.no_grad()
def predict(net,x,types):
    model,mu,sd=net
    low=x.new_tensor(Low_Coords); high=x.new_tensor(High_Coords)
    h=(high-low)/64
    size=torch.stack([find_size(low[i],high[i],64) for i in range(2)])
    with torch.device(x.device):
        coords=get_voxel_centers(size,low,high)
    grid0=create_grid_cluster_batch(coords,x[...,:2],x[...,2:],types,2,None,low,high,size)
    # Unmodified project rollout: 75 calls x 8 frames; trim final 2 predictions.
    grids,pred,nxt=ac.rollout(model,x,types,75,grid_size=(64,64),gmean=mu,gstd=sd,initial_grid=grid0)
    d=grids[0,::8]*sd[...,:2]+mu[...,:2]
    g=torch.cat([grid0,nxt[0,:-1]],dim=0)
    assert d.shape==(75,64,64,2) and g.shape==(75,64,64,4)
    f=(g[...,3]>0)&(g[...,2]==0)
    ok=f[:,1:-1,1:-1]&f[:,1:-1,:-2]&f[:,1:-1,2:]&f[:,:-2,1:-1]&f[:,2:,1:-1]
    dx=(d[:,1:-1,2:]-d[:,1:-1,:-2])/(2*h[0])
    dy=(d[:,2:,1:-1]-d[:,:-2,1:-1])/(2*h[1])
    err=((1+dx[...,0])*(1+dy[...,1])-dx[...,1]*dy[...,0]-1).abs()
    nn=ok.sum((1,2)); nb=((err>.016)&ok).sum((1,2))
    hinge=(((err-.016).clamp_min(0)**2)*ok).sum((1,2))/nn.clamp_min(1)
    torch.testing.assert_close(hinge.sum(),ac.area_preservation_loss(d,g,h,.016))
    assert torch.isfinite(pred).all() and torch.isfinite(err).all()
    diag=torch.stack([nn,nb,nb,nn*0,hinge,hinge],dim=1).cpu().numpy()
    return pred[0,:598].cpu(),ok.cpu().numpy(),err.cpu().numpy(),diag
t=time.time()
rows=[]
for i in scenes:
    scene=load_scene(ac.DATA/f'valid/sim_{i}.h5')
    types=scene['types']; water=types==1
    x=scene['sim'][:1].to(device); tt=types[None].to(device)
    gt=scene['sim'][1:,water].numpy()
    assert gt.shape[0]==598
    if a.save: np.save(out/f'ref_{i}.npy',gt)
    records={}
    for group,net in models.items():
        pred,ok,err,diag=predict(net,x,tt)
        y=pred[:,water].numpy()
        metrics,curve=ac.scores(y,gt,diag)
        if a.save:
            np.save(out/f'{group}_{i}.npy',y)
        np.savetxt(out/f'{group}_{i}_frames.csv',curve,delimiter=',',header='frame,pos_mse,vel_rmse,iou,chamfer',comments='',fmt=['%d']+['%.10g']*4)
        records[group]=(metrics,ok,err,diag)
        print(f'{i} {group} MSE={metrics["pos_mse"]:.6f} area={metrics["area_pct"]:.3f}% t={time.time()-t:.1f}s',flush=True)
    common=np.logical_and.reduce([item[1] for item in records.values()])
    assert common.sum()>0
    for group,(m,ok,err,diag) in records.items():
        bad=(err>.016)&common
        row=dict(group=group,scene=i,**{key:m[key] for key in ['pos_mse','vel_rmse','area_pct','hinge_post','cells','iou','chamfer','late_v2_ratio','late_gap']},
                 common_area_pct=100*bad.sum()/common.sum(),common_cells=int(common.sum()),coverage_pct=100*common.sum()/ok.sum(),common_hinge=np.mean(np.maximum(err[common]-.016,0)**2))
        assert np.isfinite(list(row.values())[1:]).all()
        np.savetxt(out/f'{group}_{i}_calls.csv',np.column_stack([np.arange(75)*8+1,diag[:,0],diag[:,1],diag[:,4],common.sum((1,2)),bad.sum((1,2))]),
                   delimiter=',',fmt=['%d','%d','%d','%.10g','%d','%d'],header='frame,valid,bad,hinge,common,common_bad',comments='')
        with (out/'scenes.csv').open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            if not rows: w.writeheader()
            w.writerow(row)
        rows.append(row)
print('COMPLETE',len(rows),'runs',time.time()-t,'seconds')
