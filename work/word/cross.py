from pathlib import Path
import numpy as np
D=Path('work/paper/data')
wall=np.load(D/'wall.npy')[:27]
a,b=wall[0],wall[-1]
u=b-a
L=np.linalg.norm(u)
u/=L
v=np.array([-u[1],u[0]])
print(a,b,L,np.max(np.abs((wall-a)@v)))
def calc(x,g):
    d=(x-a)@v
    s=(x-a)@u
    t,i=np.where((d[:-1]<0)&(d[1:]>=0))
    w=d[t,i]/(d[t,i]-d[t+1,i])
    z=s[t,i]+w*(s[t+1,i]-s[t,i])
    m=(z>=0)&(z<=L)
    def num(k):return np.unique(i[k]).size
    def counts(ms):return [num(ms&k) for k in [m,(z<0),(z>L),((z>.02)&(z<L-.02))]]
    right=d[299]>=0
    j=np.where((t<299)&right[i])[0]
    _,k=np.unique(i[j][::-1],return_index=True)
    last=j[::-1][k]
    print(g,'initial right',sum(d[0]>=0),'all body top bottom core',counts(t>=0),'first',min(t[m]+2,default=None),'until300',counts(t<299),'right300',sum(right),'last counts',sum(m[last]),sum(z[last]<0),sum(z[last]>L),'right598',sum(d[-1]>=0))
    if g=='G0':
        print('body by t and length',np.histogram2d(t[m]+2,z[m],bins=([0,100,150,200,250,300,400,600],np.linspace(0,L,6)))[0])
for file in ['train','infer']:
    print(file)
    f=np.load(D/(file+'.npz'))
    for g in f.files:
        if not g.endswith('iou'):calc(f[g],g)
