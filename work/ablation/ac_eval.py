"""WaterRamps A+C. Only reads existing project and checkpoints. No training."""
from pathlib import Path
import sys, math, argparse, json, csv, time
import os
PROJECT=Path(os.environ['WATER_PROJECT']).resolve() if 'WATER_PROJECT' in os.environ else next(p for p in Path(__file__).resolve().parents if (p/'core/train.py').exists())
ROOT=PROJECT/'core'
DATA=Path(os.environ.get('WATER_DATA',PROJECT/'data/WaterRamps')).resolve()
RUNS=Path(os.environ.get('WATER_WEIGHTS',PROJECT/'checkpoints')).resolve()
ORIG=RUNS/'G0'
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy.spatial import cKDTree
from data import load_scene,Low_Coords,High_Coords,Dt
from simulation import advance_bundle,rollout
from transfers import find_size,get_voxel_centers,create_grid_cluster_batch
from model import create_mode
from train import area_preservation_loss

def read_model(group,device,g3):
    loc={'G1':RUNS/'G1','G2':RUNS/'G2','G3':g3}.get(group,ORIG)
    if loc==ORIG:
        info=json.loads((loc/'best.json').read_text(encoding='utf-8'))
        w=torch.load(loc/'best.ckpt',weights_only=True,map_location='cpu')
    else:
        info=torch.load(loc/'training_state.pt',weights_only=True,map_location='cpu')
        w=info['model']
        c=info['config']
        expect={'G1':(14.822242,0.),'G2':(14.822242,2436.2994),'G3':(0.,2436.2994)}[group]
        assert (c['lambda_disp'],c['lambda_area'])==expect and c['area_epsilon']==.016
    assert info['total_step']==4680,(loc,info['total_step'])
    model=create_mode(step_per_call=8,width=64,depth=4)
    model.load_state_dict(w)
    stats=[torch.as_tensor(info[k],device=device,dtype=torch.float32).reshape(1,1,1,4) for k in ('gmean','gstd')]
    return model.to(device).eval().requires_grad_(False),*stats

def area(d,g,h):
    f=(g[...,3]>0)&(g[...,2]==0)
    ok=f[:,1:-1,1:-1]&f[:,1:-1,:-2]&f[:,1:-1,2:]&f[:,:-2,1:-1]&f[:,2:,1:-1]
    dx=(d[:,1:-1,2:]-d[:,1:-1,:-2])/(2*h[0])
    dy=(d[:,2:,1:-1]-d[:,:-2,1:-1])/(2*h[1])
    err=((1+dx[...,0])*(1+dy[...,1])-dx[...,1]*dy[...,0]-1).abs()
    n=ok.sum()
    return n,((err>.016)&ok).sum()

def correction(d,g,h,alpha):
    # For one scene: multiply the mean gradient by the valid count and h^2.
    # Limit each vector correction to 2% of a cell edge. No parameter update.
    with torch.enable_grad():
        x=d.detach().requires_grad_(True)
        loss=area_preservation_loss(x,g,h,.016)
        grad,=torch.autograd.grad(loss,x)
    n,_=area(d,g,h)
    delta=-alpha*h[0]**2*n*grad
    delta=delta*(.02*h[0]/delta.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
    return d+delta

@torch.no_grad()
def run(net,init,types,frames,group,alpha,tau,collect=True):
    model,mu,sd=net
    state=init
    low=state.new_tensor(Low_Coords)
    high=state.new_tensor(High_Coords)
    size=torch.stack([find_size(low[i],high[i],64) for i in range(2)])
    with torch.device(state.device):
        coords=get_voxel_centers(size,low,high)
    h=(high-low)/64
    grid=create_grid_cluster_batch(coords,state[...,:2],state[...,2:],types,2,None,low,high,size)
    pred=[]; diag=[]; calls=math.ceil(frames/8)
    for j in range(calls):
        d=model((grid-mu)/sd)*sd[...,:2].unsqueeze(-2)+mu[...,:2].unsqueeze(-2)
        if collect or group=='G5':
            n,bad=area(d[...,0,:],grid,h)
        trigger=(group=='G4' or (group=='G6' and j%2==0) or
                 (group=='G5' and bool(bad>tau*n)))
        if collect:
            loss_pre=area_preservation_loss(d[...,0,:],grid,h,.016)
        if trigger:
            d[...,0,:]=correction(d[...,0,:],grid,h,alpha)
        if collect:
            _,after=area(d[...,0,:],grid,h)
            loss_post=area_preservation_loss(d[...,0,:],grid,h,.016)
            diag.append(torch.stack([n,bad,after,n.new_tensor(int(trigger)),loss_pre,loss_post]))
        bundle,grid=advance_bundle(d,state,types,coords,low,high,size)
        state=bundle[:,-1]
        if collect: pred.append(bundle)
    if collect:
        return torch.cat(pred,1)[0,:frames],torch.stack(diag).cpu().numpy()

def scores(pred,gt,diag):
    p=pred[:,:,:2]; q=gt[:,:,:2]
    vp=pred[:,:,2:]/Dt; vq=gt[:,:,2:]/Dt
    pos=((p-q)**2).mean((1,2))
    vel=((vp-vq)**2).mean((1,2))
    def occ(x):
        ij=np.clip(np.floor((x-np.array(Low_Coords))*64/(np.array(High_Coords)-Low_Coords)),0,63).astype(int)
        return set((ij[:,0]*64+ij[:,1]).tolist())
    iou=[];cd=[]
    for x,y in zip(p,q):
        a,b=occ(x),occ(y)
        iou.append(len(a&b)/len(a|b))
        cd.append(.5*(cKDTree(x).query(y)[0].mean()+cKDTree(y).query(x)[0].mean()))
    n,pre,post,trig=diag[:,:4].sum(0)
    ratio=float((vp[-100:]**2).sum()/max((vq[-100:]**2).sum(),1.e-12))
    out=dict(pos_mse=float(pos.mean()),vel_rmse=float(np.sqrt(vel.mean())),
             late_v2_ratio=ratio,late_gap=abs(ratio-1),iou=np.mean(iou),chamfer=np.mean(cd),
             cells=int(n),pre_pct=100*pre/n if n else np.nan,area_pct=100*post/n if n else np.nan,
             hinge_pre=np.average(diag[:,4],weights=diag[:,0]) if n else np.nan,
             hinge_post=np.average(diag[:,5],weights=diag[:,0]) if n else np.nan,
             trigger_pct=100*trig/len(diag),calls=len(diag))
    return out,np.column_stack([np.arange(1,len(pos)+1),pos,np.sqrt(vel),iou,cd])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--g3',type=Path,default=RUNS/'G3')
    p.add_argument('--groups',nargs='+',default=['G0','G1','G2','G4','G5','G6'],choices=['G'+str(i) for i in range(7)])
    p.add_argument('--first',type=int,default=60)
    p.add_argument('--last',type=int,default=60)
    p.add_argument('--frames',type=int,default=32)
    p.add_argument('--alpha',type=float,default=.1)
    p.add_argument('--tau',type=float,default=.05)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--bench',type=int,default=0,help='full timing repetitions, after one warmup')
    p.add_argument('--check',action='store_true')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    assert 0<=a.first<=a.last<100 and 1<=a.frames<=598 and 0<=a.tau<=1 and a.alpha>=0 and a.bench>=0
    assert len(a.groups)==len(set(a.groups))
    torch.set_num_threads(4)
    torch.manual_seed(42)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'settings.json').write_text(json.dumps(dict(vars(a),root=ROOT,old_runs=RUNS,
        torch_version=torch.__version__,gpu=torch.cuda.get_device_name() if a.device=='cuda' else None,dt=Dt),default=str,indent=2),encoding='utf8')
    rows=[]
    def sync():
        if a.device=='cuda': torch.cuda.synchronize()
    for group in a.groups:
        net=read_model(group,a.device,a.g3)
        for i in range(a.first,a.last+1):
            data=load_scene(DATA/f'valid/sim_{i}.h5',slice(0,a.frames+2))
            init=data['sim'][:1].to(a.device); types=data['types'][None].to(a.device)
            args=(net,init,types,a.frames,group,a.alpha,a.tau)
            pred,diag=run(*args)
            if not torch.isfinite(pred).all(): raise ValueError((group,i,'nonfinite'))
            if a.check and group=='G0':
                with torch.no_grad():
                    ref=rollout(net[0],init,types,math.ceil(a.frames/8),grid_size=(64,64),gmean=net[1],gstd=net[2])[1][0,:a.frames]
                torch.testing.assert_close(pred,ref,atol=1e-6,rtol=1e-5)
                print('G0 matches original rollout')
            water=data['types']==1
            y=pred.cpu()[:,water].numpy()
            gt=data['sim'][1:,water].numpy()
            assert len(gt)==a.frames
            metrics,curve=scores(y,gt,diag)
            stem=a.out/f'{group}_{i}'
            np.savetxt(str(stem)+'_frames.csv',curve,delimiter=',',header='frame,pos_mse,vel_rmse,iou,chamfer',comments='')
            np.savetxt(str(stem)+'_calls.csv',np.column_stack([np.arange(len(diag))*8+1,diag]),delimiter=',',fmt=['%d']*5+['%.10g']*2,header='frame,valid,bad_before,bad_after,trigger,hinge_pre,hinge_post',comments='')
            if a.save: np.savez_compressed(str(stem)+'.npz',prediction=y,reference=gt)
            if a.bench:
                run(*args,collect=False)
                times=[]
                for _ in range(a.bench):
                    sync();t=time.perf_counter()
                    run(*args,collect=False)
                    sync();times.append(1000*(time.perf_counter()-t))
                ms=float(np.median(times))
                metrics.update(ms_frame=ms/a.frames,ms_call=ms/len(diag),ms_runs='|'.join(map(str,times)))
            row=dict(group=group,scene=i,**metrics)
            with (a.out/'scenes.csv').open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                if not rows: writer.writeheader()
                writer.writerow(row)
            rows.append(row)
            print(row,flush=True)
    with (a.out/'means.csv').open('w',newline='') as f:
        keys=[k for k in rows[0] if k not in ('group','scene','ms_runs')]
        w=csv.DictWriter(f,fieldnames=['group']+keys);w.writeheader()
        for group in a.groups:
            w.writerow(dict(group=group,**{k:np.mean([r[k] for r in rows if r['group']==group]) for k in keys}))
if __name__=='__main__':
    main()
