from summary import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import h5py,json
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#cbd7de','text.color':'#17374a','xtick.color':'#435970','ytick.color':'#435970','axes.labelcolor':'#435970','font.size':10,'axes.titlecolor':'#17374a','axes.titleweight':'bold','figure.facecolor':'white'})
loc=ROOT/'main'
ids,D=get(loc)
C=['#425670','#D37524','#117C82','#7753AD']
names=['G0  原版','G1  位移','G2  联合','G3  面积']
def legend(f,top):
    f.legend(handles=[Line2D([0],[0],color=c,label=l,linewidth=3) for c,l in zip(C,names)],loc='upper right',bbox_to_anchor=(.97,top),frameon=False,ncol=4,fontsize=10)
def heading(f,line,sub):
    f.text(.058,.94,line,fontsize=18,weight='bold',ha='left')
    f.text(.058,.892,sub,fontsize=10,color='#526579')
def clean(ax):
    ax.grid(axis='y',color='#d8e1e7',alpha=.7,lw=.7);ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6,labelsize=9)
    ax.yaxis.set_major_locator(MaxNLocator(5))
f,axes=plt.subplots(2,2,figsize=(12.6,7.4))
f.subplots_adjust(left=.082,right=.975,top=.79,bottom=.095,hspace=.47,wspace=.21)
heading(f,'长时推演中的轨迹和水域形态','sim_80–89  ·  第 4,680 步权重  ·  对每帧的 10 个场景指标取均值，曲线按连续 10 帧分段平均，末段 8 帧。')
legend(f,.985)
for j,(ax,label) in enumerate(zip(axes.flat,['粒子位置 MSE  ↓','速度 RMSE  ↓','水域占据 IoU  ↑','粒子云 Chamfer 距离  ↓'])):
    ax.set_title(label,loc='left',pad=10);clean(ax);ax.set_xlim(0,600);ax.set_xticks([1,100,200,300,400,500,598])
    for k,g in enumerate(groups):
        arr=np.loadtxt(loc/f'{g}_mean_frames.csv',delimiter=',',skiprows=1)
        data=np.array([arr[u:u+10].mean(0) for u in range(0,598,10)])
        ax.plot(data[:,0],data[:,j+1],color=C[k],lw=1.8)
    if j>=2: ax.set_xlabel('预测帧')
f.savefig(ROOT/'curves.png',dpi=180);plt.close(f)
f,axes=plt.subplots(2,2,figsize=(12.6,7.7))
f.subplots_adjust(left=.08,right=.975,top=.80,bottom=.105,hspace=.46,wspace=.20)
heading(f,'逐场景比较 · 每列为同一条轨迹','上排比较局部面积超限率，下排比较位置误差和整体重合度。横轴为 WaterRamps 验证轨迹编号。')
legend(f,.985)
for j,(ax,metric,label) in enumerate(zip(axes.flat,['area_pct','common_area_pct','pos_mse','iou'],['面积超限率 · 各组自身水域（%） ↓','面积超限率 · 四组共同水域（%） ↓','粒子位置 MSE  ↓','水域占据 IoU  ↑'])):
    ax.set_title(label,loc='left',pad=10);clean(ax);ax.set_xticks(ids)
    for i,y in enumerate(D[metric].T):
        ax.plot([ids[i]]*2,[min(y),max(y)],color='#bfcfda',lw=1.3,zorder=1)
    for k in range(4):
        ax.scatter(np.array(ids)+(k-1.5)*.092,D[metric][k],c=C[k],s=36,zorder=3,edgecolors='white',linewidths=.6)
    if j<3: ax.set_ylim(bottom=-.04*ax.get_ylim()[1])
    if j>=2: ax.set_xlabel('场景编号')
f.savefig(ROOT/'by_scene.png',dpi=180);plt.close(f)
# Preselected first scene, same scale and time points
meta=json.loads((loc/'settings.json').read_text(encoding='utf8'))
i=ids[0]
import os
if i==80 and (Path(__file__).resolve().parents[1]/'paper/data/wall.npy').exists():
    wall=np.load(Path(__file__).resolve().parents[1]/'paper/data/wall.npy')
else:
    with h5py.File(Path(os.environ.get('WATER_DATA','data/WaterRamps'))/f'valid/sim_{i}.h5') as h:
        wall=h['boundary'][0,:,:2]
f,axes=plt.subplots(3,5,figsize=(13,8.4))
f.subplots_adjust(left=.088,right=.98,bottom=.045,top=.829,wspace=.045,hspace=.045)
heading(f,f'水粒子分布 · sim_{i}','固定展示主评估集的首条轨迹。深灰为边界，蓝色为水粒子。同一行使用相同初始状态、视野和时刻。')
for col,g in enumerate(['ref']+groups):
    x=np.load(loc/f'{g}_{i}.npy',mmap_mode='r')
    for row,t in enumerate([100,300,598]):
        ax=axes[row,col]
        ax.set_facecolor('#f2f6f9')
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.scatter(wall[:,0],wall[:,1],color='#58697a',s=1.8,lw=0)
        ax.scatter(x[t-1,:,0],x[t-1,:,1],color='#1379b2',s=1.25,lw=0)
        ax.set(xticks=[],yticks=[],xlim=(.06,.94),ylim=(.06,.94),aspect='equal')
        if row==0:ax.set_title((['参考轨迹']+names)[col],fontsize=11,color=(['#233747']+C)[col])
        if col==0:ax.set_ylabel(f'第 {t} 帧',rotation=0,labelpad=26,va='center',fontsize=10)
f.savefig(ROOT/'example.png',dpi=175);plt.close(f)
