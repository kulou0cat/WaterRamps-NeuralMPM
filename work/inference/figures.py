from analysis import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#cbd7de','text.color':'#17374a','xtick.color':'#435970','ytick.color':'#435970','axes.labelcolor':'#435970','font.size':10,'axes.titlecolor':'#17374a','axes.titleweight':'bold','figure.facecolor':'white'})
C=['#506781','#D1751F','#007B71','#7954AE']
names=['G0  原版','G4  固定','G5  按需','G6  隔次']
def legend(f):
    f.legend(handles=[Line2D([0],[0],color=c,label=l,linewidth=3) for c,l in zip(C,names)],loc='upper right',bbox_to_anchor=(.97,.987),frameon=False,ncol=4,fontsize=10)
def heading(f,line,sub):
    f.text(.055,.94,line,fontsize=18,weight='bold',ha='left')
    f.text(.055,.887,sub,fontsize=10,color='#526579')
def clean(ax):
    ax.grid(axis='y',color='#d8e1e7',alpha=.7,lw=.7);ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6,labelsize=9)
def fig():
    f,axes=plt.subplots(2,2,figsize=(12.4,7.2))
    f.subplots_adjust(left=.086,right=.966,top=.776,bottom=.089,hspace=.5,wspace=.22)
    return f,axes
def bars(ax,val,label,d=2,s='',arr=None):
    clean(ax);ax.set_title(label,loc='left',pad=10)
    rects=ax.bar(names,val,color=C,width=.59)
    ax.set_ylim(0,max(max(val),np.max(arr) if arr is not None else 0)*1.23)
    for k,(r,v) in enumerate(zip(rects,val)):
        if arr is not None:
            ax.scatter(k+np.linspace(-.12,.12,arr.shape[1]),arr[k],c=C[k],s=24,edgecolors='white',lw=.8,zorder=3)
        ax.text(k,max(v,max(arr[k]) if arr is not None else 0)+ax.get_ylim()[1]*.025,f'{v:.{d}f}{s}',ha='center',size=10.5,color=C[k],weight='bold')
m=get(root/'main')
f,axes=fig()
heading(f,'局部面积和整体形态','sim_80–89  ·  各组使用同一份第 4,680 步原版权重。圆点按场景配对，正值表示比 G0 更高。')
legend(f)
bars(axes[0,0],1.e6*m['hinge_post'].mean(1),'超限平方损失（数值放大一百万倍） ↓')
bars(axes[0,1],m['area_pct'].mean(1),'面积超限率（%） ↓',3)
for ax,k,label in zip(axes[1],['area_pct','iou'],['相对 G0 的面积超限率差（百分点） ↓','相对 G0 的水域 IoU 差 ↑']):
    clean(ax); ax.axhline(0,color=C[0],ls='--',lw=1.1);ax.set_title(label,loc='left',pad=10)
    xx=np.arange(80,90)
    for j in range(1,4):
        ax.scatter(xx+(j-2)*.16,m[k][j]-m[k][0],c=C[j],s=30,zorder=5)
    ax.set_xticks(xx);ax.set_xlabel('轨迹编号')
f.savefig(base/'quality.png',dpi=160);plt.close(f)
if (root/'timing/means.csv').exists():
    times=read(root/'timing/means.csv')
    f,axes=fig()
    heading(f,'校正频率和实际推演耗时','上排左图统计主评估 10 条轨迹，其余计时取 sim_80–82。白边圆点为每个场景三轮计时的中位数。')
    legend(f)
    bars(axes[0,0],m['trigger_pct'].mean(1),'校正执行率（%）',1)
    calls=np.array([[float(r[f'sim{i}']) for i in [80,81,82]] for r in times])
    bars(axes[0,1],calls.mean(1),'平均每次网络调用（毫秒）',2,arr=calls)
    bars(axes[1,0],calls.mean(1)*75/598,'摊销每帧耗时（毫秒）',3)
    ax=axes[1,1];clean(ax)
    ax.set_title('每条轨迹相对原版的耗时变化（%）',loc='left',pad=10)
    ax.axhline(0,color=C[0],ls='--',lw=1)
    for j in range(1,4):
        x=np.arange(3)+.215*(j-2);val=100*(calls[j]/calls[0]-1)
        ax.bar(x,val,width=.18,color=C[j])
    ax.set_xticks([0,1,2],['sim_80','sim_81','sim_82'])
    f.savefig(base/'timing.png',dpi=160);plt.close(f)
if (root/'repeat/cell_transition.csv').exists() and (root/'repeat/means.csv').exists():
    tab=read(root/'repeat/cell_transition.csv');out=[]
    for group in gs[1:]:
        z=[r for r in tab if r['group']==group]
        d={k:sum(int(r[k]) for r in z) for k in list(tab[0])[3:]}
        assert d['before']-d['resolved']+d['new']==d['after']
        assert d['before']==d['persisted']+d['resolved']
        assert len(z)==sum(int(r['executions']) for r in read(root/'repeat/same_step.csv') if r['group']==group)
        out.append(dict(group=group,executions=len(z),**d))
    write(root/'repeat/cell_totals.csv',out)
    print(out)
