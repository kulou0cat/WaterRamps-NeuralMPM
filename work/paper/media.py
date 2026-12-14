"""Render the recorded particle positions, without temporal interpolation."""
import sys, csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import h5py
from functools import lru_cache
R=Path(__file__).resolve().parent
D=R/'data';D.mkdir(exist_ok=True)
names={'ref':'参考轨迹','G0':'原版','G1':'位移约束','G2':'联合约束','G3':'面积约束','G4':'每次校正','G5':'按需校正','G6':'隔次校正'}
colors={'ref':'#1c659c','G0':'#52667d','G1':'#bc620f','G2':'#00796e','G3':'#884ea9','G4':'#bc620f','G5':'#00796e','G6':'#884ea9'}
sets=[['ref','G0','G1','G2','G3'],['ref','G0','G4','G5','G6']]
if not (D/'wall.npy').exists():
    with h5py.File(R.parents[1]/'data/WaterRamps/valid/sim_80.h5') as f:
        np.save(D/'wall.npy',f['boundary'][0,:,:2])
        assert np.allclose(f['boundary'][:,:,:2],f['boundary'][0,:,:2])
wall=np.load(D/'wall.npy')
@lru_cache(None)
def font(size,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size)
def txt(ctx,x,y,s,size,fill='#123047',b=False,anchor='la'):
    ctx.text((x,y),s,font=font(size,b),fill=fill,anchor=anchor)
def points(pos,x,y,size):
    xy=(pos-[.06,.06])*(size/.88)
    xy[:,1]=size-xy[:,1]
    return np.rint(xy+[x,y]).astype(np.int32)
def dots(d,xy,r,color):
    for x,y in xy.tolist(): d.ellipse((x-r,y-r,x+r,y+r),fill=color)
def panel(pic,arr,size,rr):
    d=ImageDraw.Draw(pic)
    dots(d,points(wall,0,0,size),rr,'#344e60')
    dots(d,points(arr,0,0,size),rr,'#117ab2')
def prep(k):
    groups=sets[k]
    pref=['train','infer'][k]
    if not (D/f'{pref}.npz').exists():
        p=R.parent/['ablation/main','inference/results/main'][k]
        data={}
        for g in groups:
            data[g]=np.load(p/f'{g}_80.npy')[:,:,:2].copy()
            if g!='ref':data[g+'_iou']=np.loadtxt(p/f'{g}_80_frames.csv',delimiter=',',skiprows=1)[:,3]
        np.savez_compressed(D/f'{pref}.npz',**data)
    return dict(np.load(D/f'{pref}.npz'))
def still(k,idx,groups,fn):
    arrays=prep(k)
    size=640; gap=22
    im=Image.new('RGB',((size+gap)*len(groups)-gap,(size+gap)*len(idx)-gap),'white')
    for col,g in enumerate(groups):
        for row,t in enumerate(idx):
            cell=Image.new('RGB',(size,size),'#f1f6f9')
            panel(cell,arrays[g][t-1],size,3)
            im.paste(cell,(col*(size+gap),row*(size+gap)))
    im.save(R/fn)
still(0,[100,300,598],sets[0],'snap.png')
arr=prep(0)['ref']
assert np.array_equal(arr,prep(1)['ref'])
still(1,[300],sets[1],'infer.png')
# reference filmstrip
strip=Image.new('RGB',(6*604-16,588),'white')
for a,t in enumerate([25,125,225,325,425,525]):
    cell=Image.new('RGB',(588,588),'#f1f6f9')
    panel(cell,arr[t-1],588,3);strip.paste(cell,(604*a,0))
strip.save(R/'strip.png')
def video():
    w,h=1920,960
    output=R/'WaterRamps_sim80.mp4'
    enc=ff.write_frames(str(output),(w,h),fps=30,codec='libx264',pix_fmt_out='yuv420p',quality=None,macro_block_size=16,output_params=['-crf','17','-preset','veryfast','-threads','5','-movflags','+faststart'])
    enc.send(None)
    for k,groups in enumerate(sets):
        arrays=prep(k)
        bg=Image.new('RGB',(w,h),'#f8fbfc')
        d=ImageDraw.Draw(bg)
        d.rectangle((0,0,w,122),fill='#102f45')
        txt(d,53,20,'NEURALMPM     /     WATERRAMPS                                          SIM_80',20,'#7dd8cb',True)
        txt(d,50,52,['01   训练期消融   /   位移与面积约束','02   推理期校正   /   固定与按需触发'][k],38,'white',True)
        txt(d,1864,21,'同一初始状态     ·     第 4,680 步权重',22,'#e5f2f4',False,'ra')
        txt(d,50,642,'水域重合度  IoU',27,b=True)
        txt(d,1864,651,'曲线为当前轨迹的逐帧测量值，越高表示水域重合越多',19,'#496376',False,'ra')
        left,right,top,bot=122,1850,703,880
        for v in [0,.2,.4,.6,.8,1.0]:
            y=int(bot-(bot-top)*v)
            d.line((left,y,right,y),fill='#d1dde4',width=2)
            txt(d,99,y,str(v),18,'#526475',False,'rm')
        for t in [1,100,200,300,400,500,598]:
            x=left+(t-1)/597*(right-left)
            txt(d,x,bot+12,str(t),18,'#526475',False,'ma')
        txt(d,51,933,'蓝色为水粒子，深灰色为边界。保留全部预测帧，播放速度为 30 帧/秒。',18,'#475f6f',False,'lm')
        for j,g in enumerate(groups):
            x=48+369*j
            d.rectangle((x,150,x+6,185),fill=colors[g])
            txt(d,x+18,166,('' if j==0 else g+'   ')+names[g],26,colors[g],True,'lm')
            d.rectangle((x,206,x+346,552),fill='#eaf2f6')
            dots(d,points(wall,x,206,346),1,'#384d5e')
            if j==0:txt(d,x+173,592,'水粒子  /  1,367',21,'#496376',False,'mm')
        curves={}
        for g in groups[1:]:
            v=arrays[g+'_iou']
            print(k,g,v.min(),flush=True)
            curves[g]=[(int(left+t/597*(right-left)),int(bot-(bot-top)*z)) for t,z in enumerate(v)]
        for t in range(598):
            pic=bg.copy();d=ImageDraw.Draw(pic)
            txt(d,1864,56,f'预测帧    {t+1:03d} / 598',33,'white',True,'ra')
            for j,g in enumerate(groups):
                x=48+369*j
                dots(d,points(arrays[g][t],x,206,346),1,'#117ab2')
                if j:
                    txt(d,x+173,592,'IoU   %.3f'%arrays[g+'_iou'][t],24,colors[g],True,'mm')
                    if t:d.line(curves[g][:t+1],fill=colors[g],width=3)
                    a,b=curves[g][t];d.ellipse((a-5,b-5,a+5,b+5),fill=colors[g])
            if t in (0,299,597):pic.save(R/f'check{k}_{t}.png')
            enc.send(pic.tobytes())
        for _ in range(32):enc.send(pic.tobytes())
    enc.close()
if '--movie' in sys.argv: video()

