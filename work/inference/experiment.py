"""Run from the folder containing ac_eval.py. Re-use previously locked settings for independent repeats."""
from pathlib import Path
import argparse,csv,json,hashlib,time,sys
import ac_eval as ac
from ac_eval import np,torch,ROOT,ORIG,load_scene
base=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('stage',choices=['dev','main','repeat','timing','all'])
p.add_argument('--out',type=Path,default=base/'results')
a=p.parse_args();root=a.out.resolve()
root.mkdir(exist_ok=True,parents=True)
torch.manual_seed(42);torch.set_num_threads(4)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
dev='cuda'
net=ac.read_model('G0',dev,None)
groups=['G0','G4','G5','G6']
start=time.perf_counter()
meta=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),frames=598,checkpoint=4680,dt=ac.Dt,seed=42,
          sha256={str(path.name):hashlib.sha256(path.read_bytes()).hexdigest() for path in [ORIG/'best.ckpt',ORIG/'best.json',base/'ac_eval.py',ROOT/'simulation.py',ROOT/'train.py',ROOT/'transfers.py']})
def append(path,r):
    first=not path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r))
        if first:w.writeheader()
        w.writerow(r)
def data(i):
    scene=load_scene(ac.DATA/f'valid/sim_{i}.h5')
    water=scene['types']==1
    return scene['sim'][:1].to(dev),scene['types'][None].to(dev),water,scene['sim'][1:,water].numpy()
def announce(s): print(round(time.perf_counter()-start,1),s,flush=True)
def stage(name):
    global folder
    folder=root/name;folder.mkdir(exist_ok=False)
    (folder/'settings.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    announce(name)
def score(d,i,g,alpha,tau):
    x,types,water,gt=d
    pred,diag=ac.run(net,x,types,598,g,alpha,tau)
    assert torch.isfinite(pred).all() and diag.shape==(75,6)
    y=pred.cpu()[:,water].numpy()
    assert y.shape==gt.shape and len(gt)==598
    m,curve=ac.scores(y,gt,diag)
    assert np.isfinite(list(m.values())).all()
    key=f'{g}_{i}' if folder.name!='dev' else f'{g}_{alpha}_{tau}_{i}'
    row=dict(group=g,alpha=alpha,tau=tau,scene=i,**m)
    np.savetxt(folder/(key+'_calls.csv'),np.column_stack([np.arange(75)*8+1,diag]),delimiter=',',fmt=['%d']*5+['%.10g']*2,header='frame,valid,bad_before,bad_after,trigger,hinge_pre,hinge_post',comments='')
    np.savetxt(folder/(key+'_frames.csv'),curve,delimiter=',',header='frame,pos_mse,vel_rmse,iou,chamfer',comments='',fmt=['%d']+['%.10g']*4)
    if folder.name=='main':
        np.save(folder/(key+'.npy'),y)
        if g=='G0': np.save(folder/f'ref_{i}.npy',gt)
    append(folder/'scenes.csv',row)
    announce(f'{key} area {m["area_pct"]:.4f}%, mse {m["pos_mse"]:.6f}, iou {m["iou"]:.4f}, trigger {m["trigger_pct"]:.1f}%')
    return row
def avg(rows):
    r={k:rows[0][k] for k in ['group','alpha','tau']}
    for k in list(rows[0])[4:]:r[k]=float(np.mean([q[k] for q in rows]))
    append(folder/'means.csv',r)
    return r
if a.stage in ['dev','all']:
    stage('dev')
    scenes={i:data(i) for i in range(60,63)}
    def trial(g,alpha,tau):return avg([score(d,i,g,alpha,tau) for i,d in scenes.items()])
    b=trial('G0',0,0)
    candidates=[trial('G4',v,0) for v in [.03,.10,.30]]
    def accept(r):return r['pos_mse']<=1.05*b['pos_mse'] and r['iou']>=b['iou']-.01
    ok=[r for r in candidates if accept(r) and r['area_pct']<b['area_pct']]
    fixed=min(ok,key=lambda r:(r['area_pct'],r['alpha'])) if ok else candidates[1]
    alpha=fixed['alpha']
    announce(f'alpha={alpha}, qualifying={len(ok)}')
    adaptive=[trial('G5',alpha,v) for v in [.01,.05,.10]]
    eligible=[r for r in adaptive if accept(r) and r['area_pct']<=fixed['area_pct']+.2]
    selected=min(eligible,key=lambda r:(r['trigger_pct'],r['area_pct'])) if eligible else adaptive[1]
    lock=dict(alpha=alpha,tau=selected['tau'],eligible_alpha=[r['alpha'] for r in ok],eligible_tau=[r['tau'] for r in eligible],baseline_sha256=meta['sha256']['best.ckpt'])
    with (root/'lock.json').open('x') as f:json.dump(lock,f,indent=2)
    announce(lock)
lock=json.loads((root/'lock.json').read_text())
assert lock['baseline_sha256']==meta['sha256']['best.ckpt']
alpha=lock['alpha'];tau=lock['tau']
def params(g):return (alpha if g!='G0' else 0,tau if g=='G5' else 0)
if a.stage in ['main','all','repeat']:
    stage('repeat' if a.stage=='repeat' else 'main')
    rows=[]
    for i in range(80,90):
        d=data(i)
        for g in groups: rows.append(score(d,i,g,*params(g)))
    for g in groups: avg([r for r in rows if r['group']==g])
if a.stage in ['timing','all']:
    stage('timing')
    for i in range(80,83):
        x,tt,*_=data(i)
        times={g:[] for g in groups}
        for rep in range(4):
            k=(i-80+rep)%4
            for order,g in enumerate(groups[k:]+groups[:k]):
                torch.cuda.synchronize()
                t=time.perf_counter()
                ac.run(net,x,tt,598,g,*params(g),collect=False)
                torch.cuda.synchronize()
                elapsed=1000*(time.perf_counter()-t)
                if rep>0:times[g].append(elapsed)
                append(folder/'raw.csv',dict(scene=i,rep=rep,order=order+1,group=g,total_ms=elapsed,ms_call=elapsed/75,ms_frame=elapsed/598))
            announce(f'{i} timing round {rep}')
        for g in groups:
            t=float(np.median(times[g]))
            append(folder/'scenes.csv',dict(scene=i,group=g,total_ms=t,ms_call=t/75,ms_frame=t/598))
announce('DONE')
