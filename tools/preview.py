"""A sampled preview of the original particle coordinates. No interpolated frames."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
R=Path(__file__).resolve().parents[1]
D=R/'work/paper/data'
names=['ref','G0','G1','G2','G3']
with np.load(D/'train.npz') as z: parts=[z[k] for k in names]
im=Image.new('RGB',(1000,251),'white')
dr=ImageDraw.Draw(im)
def xy(p,j):
    q=(p-.06)*(190/.88)
    q[:,1]=190-q[:,1]
    return np.rint(q+[5+j*200,38]).astype('int32')
walls=np.load(D/'wall.npy')
for j,label in enumerate(['Reference','G0   Base','G1   Displacement','G2   Both','G3   Area']):
    dr.text((j*200+100,17),label,fill='#142e45',font=ImageFont.load_default(size=16),anchor='mm')
    dr.rectangle((j*200+5,38,j*200+195,228),fill='#f1f6fa')
    for x,y in xy(walls,j).tolist():dr.rectangle((x,y,x+1,y+1),fill='#314c5b')
frames=[]
ticks=list(range(0,598,6))+[597]
for t in ticks:
    pic=im.copy()
    d=ImageDraw.Draw(pic)
    for j,part in enumerate(parts):
        for x,y in xy(part[t],j).tolist():d.rectangle((x,y,x+1,y+1),fill='#107cb6')
    d.text((500,239),f'WaterRamps    /    sim_80      {t+1:03d} / 598',font=ImageFont.load_default(size=13),anchor='mm',fill='#142e45')
    frames.append(pic.quantize(64))
frames[0].save(R/'outputs/preview.gif',save_all=True,append_images=frames[1:],loop=0,duration=[110]*(len(frames)-1)+[1100],disposal=2)
