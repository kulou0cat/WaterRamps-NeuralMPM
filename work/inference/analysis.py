"""Rebuild comparisons from results/ (no inference)."""
from pathlib import Path
import json,csv,numpy as np
base=Path(__file__).resolve().parent
root=base/'results'
gs=['G0','G4','G5','G6']
keys=['pos_mse','vel_rmse','iou','chamfer','late_v2_ratio','late_gap','area_pct','hinge_post','pre_pct','hinge_pre','trigger_pct']
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(loc):
    sr=read(loc/'scenes.csv')
    s={(r['group'],int(r['scene'])):r for r in sr}
    ids=sorted(set(i for _,i in s))
    assert len(ids)==10 and len(sr)==40
    return {k:np.array([[float(s[g,i][k]) for i in ids] for g in gs]) for k in keys}
def check(loc):
    n=0
    for r in read(loc/'scenes.csv'):
        g=r['group']; i=int(r['scene'])
        prefix=(f'{g}_{r["alpha"]}_{r["tau"]}_{i}' if loc.name=='dev' else f'{g}_{i}')
        calls=np.loadtxt(loc/(prefix+'_calls.csv'),skiprows=1,delimiter=',')
        frames=np.loadtxt(loc/(prefix+'_frames.csv'),skiprows=1,delimiter=',')
        assert calls.shape==(75,7) and frames.shape==(598,5)
        assert np.isfinite(calls).all() and np.isfinite(frames).all()
        assert np.all(calls[:,0]==np.arange(1,599,8)) and np.all(frames[:,0]==np.arange(1,599))
        _,valid,before,after,trig,pre,post=calls.T
        expected={'G0':np.zeros(75),'G4':np.ones(75),'G5':before>float(r['tau'])*valid,'G6':np.arange(75)%2==0}[g]
        assert np.all(trig==expected)
        assert np.all(before[trig==0]==after[trig==0])
        assert np.allclose(pre[trig==0],post[trig==0],atol=1e-12)
        for k,value in dict(pos_mse=frames[:,1].mean(),vel_rmse=np.sqrt((frames[:,2]**2).mean()),iou=frames[:,3].mean(),chamfer=frames[:,4].mean(),
                        area_pct=100*after.sum()/valid.sum(),pre_pct=100*before.sum()/valid.sum(),trigger_pct=100*trig.mean(),
                        hinge_pre=np.average(pre,weights=valid),hinge_post=np.average(post,weights=valid)).items():
            assert np.isclose(float(r[k]),value,rtol=2.e-6,atol=1.e-12),(prefix,k,value,r[k])
        n+=1
    assert n==(21 if loc.name=='dev' else 40)
def calc(name):
    loc=root/name; check(loc)
    if name=='dev':return
    d=get(loc); rng=np.random.default_rng(42)
    idx=rng.integers(0,10,(20000,10));paired=[];details=[];effect=[]
    for a,b in [(1,0),(2,0),(3,0),(2,1),(2,3),(3,1)]:
        key=gs[a]+'-'+gs[b]
        for k in keys:
            x=d[k][a]-d[k][b]
            lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
            wins=int((x>0 if k=='iou' else x<0).sum()) if k not in ['late_v2_ratio','trigger_pct'] else ''
            paired.append(dict(pair=key,metric=k,mean_delta=x.mean(),median_delta=np.median(x),ci025=lo,ci975=hi,improved=wins,ties=int((x==0).sum())))
        for j in range(10):
            details.append(dict(pair=key,scene=80+j,**{k:d[k][a,j]-d[k][b,j] for k in keys}))
    for j,g in enumerate(gs):
        # Each row contains the count of exceeding cells and the loss before and after the same action.
        m=np.concatenate([np.loadtxt(loc/f'{g}_{i}_calls.csv',delimiter=',',skiprows=1) for i in range(80,90)])
        _,valid,before,after,trig,pre,post=m.T
        effect.append(dict(group=g,executions=int(trig.sum()),candidates=len(trig),calls_bad_fewer=int((after<before).sum()),
            calls_bad_more=int((after>before).sum()),calls_bad_same=int((after==before).sum()),calls_hinge_lower=int((post<pre).sum()),
            calls_hinge_higher=int((post>pre).sum()),calls_hinge_lower_and_bad_more=int(((post<pre)&(after>before)).sum()),
            cells_before=int(before.sum()),cells_after=int(after.sum()),avg_pct_delta=(d['area_pct'][j]-d['pre_pct'][j]).mean(),
            avg_hinge_drop_pct=100*(1-d['hinge_post'][j].mean()/d['hinge_pre'][j].mean())))
    write(loc/'paired.csv',paired);write(loc/'deltas.csv',details);write(loc/'same_step.csv',effect)
    print(name)
    for j,g in enumerate(gs):
        print(g,' '.join(f'{k}={v[j].mean():.6g}' for k,v in d.items()))
    for r in effect: print(r)
    for r in paired:
        if r['metric'] in ['area_pct','pos_mse','hinge_post','iou'] and r['pair'] in ['G4-G0','G5-G0','G6-G0','G5-G4']:
            print(r['pair'],r['metric'],*(f'{r[k]:.5g}' for k in ['mean_delta','ci025','ci975','improved']))
def timing():
    loc=root/'timing'
    raw=read(loc/'raw.csv')
    assert len(raw)==48
    rows=[]
    for g in gs:
        s=[r for r in raw if r['group']==g and int(r['rep'])>0]
        v=np.array([float(r['ms_call']) for r in s])
        z=[np.median([float(r['ms_call']) for r in s if int(r['scene'])==i]) for i in (80,81,82)]
        assert len(v)==9 and np.all(v>0)
        rows.append(dict(group=g,sim80=z[0],sim81=z[1],sim82=z[2],ms_call=np.mean(z),ms_frame=np.mean(z)*75/598,
                  median9=np.median(v),min9=min(v),max9=max(v),p25=np.quantile(v,.25),p75=np.quantile(v,.75)))
    for row in rows:
        row['vs_G0_pct']=100*(row['ms_call']/rows[0]['ms_call']-1)
        row['vs_G4_pct']=100*(row['ms_call']/rows[1]['ms_call']-1)
        print(row)
    write(loc/'means.csv',rows)
if __name__=='__main__':
    import sys
    for s in sys.argv[1:]:
        if s=='timing':timing()
        else:calc(s)
