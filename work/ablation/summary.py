"""Aggregate scene-level paired differences, without treating frames as independent."""
from pathlib import Path
import csv, numpy as np,sys
ROOT=Path(__file__).resolve().parent
groups=['G0','G1','G2','G3']
metrics=['pos_mse','vel_rmse','area_pct','common_area_pct','hinge_post','common_hinge','iou','chamfer','late_v2_ratio','late_gap','coverage_pct','cells','common_cells']
compare={'G1-G0':[-1,1,0,0],'G3-G0':[-1,0,0,1],'G2-G1':[0,-1,1,0],'G2-G3':[0,0,1,-1],'G2-G0':[-1,0,1,0],'G3-G1':[0,-1,0,1],
         'area_main':[-.5,-.5,.5,.5],'disp_main':[-.5,.5,.5,-.5],'interaction':[1,-1,1,-1]}
def save(file,rows):
    with file.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(path):
    with (path/'scenes.csv').open() as f:
        z=list(csv.DictReader(f))
    by={(r['group'],int(r['scene'])):r for r in z}
    ids=sorted(set(i for g,i in by))
    assert len(by)==len(z)==len(ids)*4==40
    data={k:np.array([[float(by[g,i][k]) for i in ids] for g in groups]) for k in metrics}
    return ids,data
def summarize(path):
    ids,data=get(path)
    out=[];phase=[];paired=[];details=[]
    for j,g in enumerate(groups):
        row=dict(group=g,scenes=len(ids))
        for k,x in data.items(): row[k]=x[j].mean()
        out.append(row)
        curves=[]
        for b,i in enumerate(ids):
            arr=np.loadtxt(path/f'{g}_{i}_frames.csv',delimiter=',',skiprows=1)
            calls=np.loadtxt(path/f'{g}_{i}_calls.csv',delimiter=',',skiprows=1)
            assert arr.shape==(598,5) and calls.shape==(75,6)
            assert np.isfinite(arr).all() and np.isfinite(calls).all()
            assert np.allclose(arr[:,0],np.arange(1,599)) and np.allclose(calls[:,0],np.arange(1,599,8))
            check={'pos_mse':arr[:,1].mean(),'vel_rmse':np.sqrt((arr[:,2]**2).mean()),'iou':arr[:,3].mean(),'chamfer':arr[:,4].mean(),
                   'area_pct':100*calls[:,2].sum()/calls[:,1].sum(),'common_area_pct':100*calls[:,5].sum()/calls[:,4].sum()}
            for k,v in check.items(): assert np.isclose(v,data[k][j,b],rtol=1.e-5,atol=1.e-8)
            curves.append(arr)
        curves=np.stack(curves)
        for lo,hi in [(1,100),(101,498),(499,598)]:
            s=curves[:,lo-1:hi]
            phase.append(dict(group=g,first=lo,last=hi,pos_mse=s[:,:,1].mean(),vel_rmse=np.sqrt((s[:,:,2]**2).mean(1)).mean(),iou=s[:,:,3].mean(),chamfer=s[:,:,4].mean()))
        np.savetxt(path/f'{g}_mean_frames.csv',curves.mean(0),delimiter=',',header='frame,pos_mse,vel_rmse,iou,chamfer',comments='')
    draws=np.random.default_rng(42).integers(0,len(ids),size=(20000,len(ids)))
    for key,w in compare.items():
        diff={k:np.array(w)@x for k,x in data.items()}
        for b,i in enumerate(ids):
            details.append(dict(contrast=key,scene=i,**{k:v[b] for k,v in diff.items()}))
        for k,v in diff.items():
            ci=np.quantile(v[draws].mean(1),[.025,.975])
            win=(v>0 if k=='iou' else v<0)
            paired.append(dict(contrast=key,metric=k,mean=v.mean(),median=np.median(v),p025=ci[0],p975=ci[1],
                               improved=int(win.sum()) if key!='interaction' and k not in ('cells','common_cells','late_v2_ratio','coverage_pct') else '',
                               n=len(v),ties=int((v==0).sum())))
    for name,rows in [('means',out),('paired',paired),('scene_deltas',details),('phases',phase)]:save(path/(name+'.csv'),rows)
    print(path.name)
    for row in out: print(row['group'],' '.join(f'{k}={row[k]:.6g}' for k in metrics[:10]))
    for key in compare:
        print(key,' '.join(f"{r['metric']}={r['mean']:.4g}({r['improved']})" for r in paired if r['contrast']==key and r['metric'] in ['area_pct','common_area_pct','pos_mse','vel_rmse','iou','chamfer']))
if __name__=='__main__':
    for name in sys.argv[1:]: summarize(ROOT/name)
