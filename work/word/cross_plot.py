import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import csv
D=Path('work/paper/data')
wall=np.load(D/'wall.npy')
ramp=wall[0:27]
a,b=ramp[0],ramp[-1]
u=b-a
L=np.linalg.norm(u);u/=L
v=np.array([-u[1],u[0]])
assert abs((ramp-a)@v).max()<1e-6 and np.all(np.diff((ramp-a)@u)>0)
f=np.load(D/'train.npz')
groups=['ref','G0','G1','G2','G3']
def cross(x):
    d=(x-a)@v
    s=(x-a)@u
    t,i=np.where((d[:-1]<0)&(d[1:]>=0))
    w=d[t,i]/(d[t+1,i]-d[t,i])
    z=s[t,i]-w*(s[t+1,i]-s[t,i])
    m=(z>=0)&(z<=L)
    def cum(mask):
        idx=np.unique(i[mask],return_index=True)[1]
        return np.bincount(t[mask][idx]+2,minlength=599).cumsum()
    core=m&(z>.02)&(z<L-.02)
    print('counts',cum(m)[300],cum(core)[300],cum(m)[598],'bottom 20%',cum(m&(z>=0.8*L))[300], 'at least .01 each side within +/-8',cum(core&(d[np.maximum(0,t-8),i]<-.01)&(d[np.minimum(597,t+9),i]>.01))[300])
    return cum(m),cum(core)
counts={g:cross(f[g]) for g in groups}
im=Image.new('RGB',(1800,975),'white')
dr=ImageDraw.Draw(im)
def txt(x,y,s,z=28,b=False,anchor='la'):
    dr.text((x,y),s,'#111111',font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',z),anchor=anchor)
txt(55,29,'隔板穿越诊断',45,True)
txt(1745,46,'WaterRamps   /   sim_80    ·    1,367 个水粒子',27,False,'ra')
txt(56,113,'第 300 帧的水粒子分布',31,True)
for k,g in enumerate(['ref','G0']):
    x0=55+432*k;y0=184;W=412
    def tr(q):return (x0+(q[0]-.06)*W/.88,y0+(.94-q[1])*W/.88)
    for pts,r,col in [(wall[27:],3,'#435567'),(f[g][299],2.4,'#1973ad')]:
        for p in pts:
            x,y=tr(p);dr.ellipse((x-r,y-r,x+r,y+r),fill=col)
    dr.line([tr(a),tr(b)],fill='#c73322',width=5)
    for p in (a,b):
        x,y=tr(p);dr.ellipse((x-5,y-5,x+5,y+5),fill='#c73322')
    txt(x0+W/2,615,['参考轨迹','G0 原版'][k],27,True,'ma')
txt(970,113,'累计穿过板身的粒子数',31,True)
left=1050;right=1725;bottom=580;top=197
def pt(t,n):return left+(right-left)*t/598,bottom-(bottom-top)*n/800
for n in range(0,801,200):
    x,y=pt(0,n);dr.line((left,y,right,y),'#dfe3e7',2)
    txt(left-16,y,str(n),22,False,'rm')
for t in (1,150,300,450,598):
    x,y=pt(t,0)
    txt(x,y+16,str(t),22,False,'ma')
    if t==300:dr.line((x,top,x,bottom),'#868f97',2)
for k,g in enumerate(['ref','G0']):
    c=counts[g][0];col=['#1973ad','#bc4a18'][k]
    dr.line([pt(t,c[t]) for t in range(1,599)],col,5)
    x,y=pt(300,c[300]);dr.ellipse((x-8,y-8,x+8,y+8),fill=col)
    txt(x+16,y-39,['参考  15','G0  606'][k],25,True)
txt(1380,641,'预测帧',23,False,'ma')
dr.line((54,701,1746,701),'#b3bdc4',2)
txt(56,725,'剔除隔板两端各 0.02 后，第 300 帧前（含）仍有 356 个 G0 粒子穿过板身，参考轨迹为 8 个。',29,True)
txt(56,800,'红色线段连接隔板首尾边界粒子的中心。若相邻帧中同一粒子的运动线段从左向右与红线段相交，则记为一次穿越。',25)
txt(56,850,'按粒子编号去重，绕过端点不计。右图只统计参考轨迹与 G0，使用训练消融对比图的同一批数据。',25)
txt(56,900,'该指标衡量几何穿越，不等同于原仿真器的碰撞判定。',25)
im.save('outputs/sim80_ramp_crossing.png')
im.resize((900,488)).save('work/word/cross_preview.png')
