"""New process, same locked parameters. Observe cell transitions, without changing inputs or updates."""
import ac_eval as ac
from ac_eval import torch,np
import csv,sys,runpy
from pathlib import Path
base=Path(__file__).resolve().parent
root=base/'results'
old=ac.correction
rawrun=ac.run
records=[]
def err(d,h):
    dx=(d[:,1:-1,2:]-d[:,1:-1,:-2])/(2*h[0])
    dy=(d[:,2:,1:-1]-d[:,:-2,1:-1])/(2*h[1])
    return ((1+dx[...,0])*(1+dy[...,1])-dx[...,1]*dy[...,0]-1).abs()
@torch.no_grad()
def observe(d,g,h,alpha):
    updated=old(d,g,h,alpha)
    f=(g[...,3]>0)&(g[...,2]==0)
    ok=f[:,1:-1,1:-1]&f[:,1:-1,:-2]&f[:,1:-1,2:]&f[:,:-2,1:-1]&f[:,2:,1:-1]
    a,b=err(d,h),err(updated,h)
    prev=ok&(a>.016)
    post=ok&(b>.016)
    new=post&(~prev); resolved=prev&(~post)
    # Diagnostics only: margin 0.001 (0.1 percentage point), severe 0.032 (twice epsilon).
    records.append(torch.stack([prev.sum(),post.sum(),new.sum(),resolved.sum(),(new&(b<=.017)).sum(),
                  (prev&(a>.032)).sum(),(post&(b>.032)).sum(),(prev&(b<a)).sum(),(prev&post).sum()]))
    return updated
names='before after new resolved new_to_017 above_032_before above_032_after previously_bad_reduced persisted'.split()
num=0
def tracked(*args,**kwargs):
    global num
    records.clear()
    pred,diag=rawrun(*args,**kwargs)
    group=args[4];i=80+num//4;num+=1
    jj=np.where(diag[:,3]>0)[0]
    if len(records):
        vals=torch.stack(records).cpu().numpy()
        assert len(vals)==len(jj) and np.array_equal(vals[:,:2],diag[jj,1:3])
        assert (vals[:,0]-vals[:,3]+vals[:,2]==vals[:,1]).all()
        out=root/'repeat'/'cell_transition.csv'
        first=not out.exists()
        with out.open('a',newline='') as f:
            w=csv.writer(f)
            if first:w.writerow(['group','scene','frame']+names)
            for j,v in zip(jj,vals):w.writerow([group,i,8*j+1]+v.tolist())
    else:assert len(jj)==0
    return pred,diag
ac.correction=observe
ac.run=tracked
sys.argv=['experiment.py','repeat']
runpy.run_path(str(base/'experiment.py'),run_name='__main__')
assert num==40
