"""Summarize matched trajectories and draw plots for ac_eval.py."""
from pathlib import Path
import argparse,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
p.add_argument('--example',type=int)
a=p.parse_args(); d=a.folder
if not (d/'means.csv').is_file(): raise SystemExit('Wait for ac_eval.py to finish')
with (d/'scenes.csv').open() as f:
    data={(r['group'],int(r['scene'])):r for r in csv.DictReader(f)}
groups=sorted({k[0] for k in data})
scenes=sorted({k[1] for k in data})
pairs=[('G1','G0'),('G2','G1'),('G2','G0'),('G3','G0'),('G2','G3'),
       ('G4','G0'),('G4','G3'),('G5','G0'),('G5','G4'),('G5','G6')]
with (d/'paired.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['method','baseline','metric','n','mean_delta','median_delta','wins','ties'])
    for g,b in pairs:
        if g not in groups or b not in groups: continue
        for key in ['pos_mse','vel_rmse','area_pct','iou','chamfer','late_gap','ms_call']:
            if key not in data[g,scenes[0]]: continue
            v=np.array([float(data[g,i][key])-float(data[b,i][key]) for i in scenes])
            assert np.isfinite(v).all()
            w.writerow([g,b,key,len(v),v.mean(),np.median(v),int((v>0 if key=='iou' else v<0).sum()),int((v==0).sum())])
fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
for g in groups:
    arr=np.stack([np.loadtxt(d/f'{g}_{i}_frames.csv',delimiter=',',skiprows=1,ndmin=2) for i in scenes]).mean(0)
    for j,(ax,name) in enumerate(zip(axes.flat,['Position MSE','Velocity RMSE','Occupancy IoU','Chamfer distance']),1):
        ax.plot(arr[:,0],arr[:,j],lw=1.2,label=g)
        ax.set(xlabel='Predicted frame',title=name)
        ax.grid(alpha=.18)
axes[0,0].legend(fontsize=8,ncol=3)
fig.suptitle(f'Mean frame metrics across {len(scenes)} scene(s)')
fig.savefig(d/'curves.png',dpi=180)
plt.close(fig)
if a.example is not None:
    chosen=[g for g in ['G0','G2','G3','G4','G5'] if g in groups]
    if not chosen: raise SystemExit('No matching example groups')
    first=np.load(d/f'{chosen[0]}_{a.example}.npz')['reference']
    series=[('Reference',first)]+[(g,np.load(d/f'{g}_{a.example}.npz')['prediction']) for g in chosen]
    frames=sorted(set(min(len(first),k) for k in [100,300,598]))
    fig,axes=plt.subplots(len(frames),len(series),squeeze=False,figsize=(len(series)*2.1,len(frames)*2.2),layout='constrained')
    for j,(name,x) in enumerate(series):
        for r,t in enumerate(frames):
            ax=axes[r,j]
            ax.scatter(x[t-1,:,0],x[t-1,:,1],s=.65,c='#0c739e',linewidths=0)
            ax.set(xlim=(.08,.92),ylim=(.08,.92),xticks=[],yticks=[],aspect='equal')
            if r==0: ax.set_title(name)
            if j==0: ax.set_ylabel(f'Frame {t}')
    fig.suptitle(f'Water particles | sim_{a.example}')
    fig.savefig(d/'particles.png',dpi=180)
    plt.close(fig)
