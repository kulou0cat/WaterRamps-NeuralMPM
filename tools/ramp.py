"""Sim_80 only. No HDF5 or model required. Count left-to-right crossings."""
from pathlib import Path
import csv
import numpy as np
import sys
R=Path(__file__).resolve().parents[1]
D=R/'work/paper/data'
ramp=np.load(D/'wall.npy')[:27]
a,b=ramp[0],ramp[-1]
u=b-a
L=np.linalg.norm(u)
u/=L
v=np.array([-u[1],u[0]])
assert abs((ramp-a)@v).max()<1e-6 and np.all(np.diff((ramp-a)@u)>0)
def counts(x):
    assert x.shape==(598,1367,2)
    d=(x-a)@v
    s=(x-a)@u
    t,i=np.where((d[:-1]<0)&(d[1:]>=0))
    z=s[t,i]+(s[t+1,i]-s[t,i])*(-d[t,i])/(d[t+1,i]-d[t,i])
    def unique(n,m):
        return len(np.unique(i[(t+2<=n)&(z>=m)&(z<=L-m)]))
    return unique(300,0),unique(300,.02),unique(598,0)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['experiment','model','water_particles','cross_300','interior_300','cross_598','cross_598_pct'])
for exp in ['train','infer']:
    with np.load(D/(exp+'.npz')) as f:
        for group in f.files:
            if group.endswith('_iou'):continue
            n,j,k=counts(f[group])
            w.writerow([exp,group,1367,n,j,k,round(100*k/1367,4)])
