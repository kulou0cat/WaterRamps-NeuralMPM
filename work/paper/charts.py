from pathlib import Path
import csv,math,base64
R=Path(__file__).resolve().parent
D=R/'data'
def read(f):return list(csv.DictReader((D/f).open(encoding='utf-8-sig')))
C=['#516782','#b75612','#007868','#8051aa']
navy='#12334b';teal=C[2];grey='#466276'
def text(x,y,s,size=13,c=navy,w=400,anchor='middle'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{anchor}">{s}</text>'
def rect(x,y,w,h,c):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'
def line(x,y,u,v,c='#c5d4db',width=1):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{width}"/>'
def svg(s,height):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 {height}" style="width:100%;display:block;font-family:Microsoft YaHei,Arial">{s}</svg>'
def network():
    s='<defs><marker id="ar" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#527182"/></marker></defs>'
    def arrow(d):return f'<path d="{d}" fill="none" stroke="#527182" stroke-width="1.6" marker-end="url(#ar)"/>'
    for i,(label,info) in enumerate([('粒子状态','位置与位移'),('P2G','64 × 64 网格'),('U-Net','连续 8 帧位移'),('首帧校正','推理时可选'),('G2P','更新水粒子')]):
        x=1+i*136;c=[navy,navy,navy,teal,navy][i]
        s+=rect(x,12,114,63,c)+text(x+57,37,label,15,'white',700)+text(x+57,58,info,12,'#e8f4ff')
        if i<4:s+=arrow(f'M{x+114} 43h20')
    s+=arrow('M602 75V103H58V76')+rect(199,91,262,22,'white')+text(330,107,'用第 8 帧状态构造下一组输入',13,grey)
    for i,(k,title,sub) in enumerate([('A','训练时更新网络参数','位置监督 + 可选位移项、面积项'),('B','推理时固定网络参数','只对预测块的首帧位移做一次梯度校正')]):
        x=1+i*338
        s+=rect(x,130,319,66,['#eef3f8','#e6f4f0'][i])+text(x+14,155,k+'   '+title,14,[navy,teal][i],700,'start')+text(x+14,178,sub,13,grey,400,'start')
    return svg(s,200)
def ablation():
    d=read('train_scenes.csv');s=''
    for i,(field,title,fmt) in enumerate([('area_pct','内部面积超限率（%） ↓','.3f'),('pos_mse','位置 MSE ↓','.5f'),('iou','水域 IoU ↑','.4f')]):
        x=83+i*194
        s+=text(x+87,19,title,13,navy,700)
        for j,g in enumerate(['G0','G1','G2','G3']):
            y=49+40*j
            if i==0:s+=text(0,y+4,g+[' 原版',' 位移',' 联合',' 面积'][j],13,C[j],700,'start')
            vals=[float(r[field]) for r in d if r['group']==g]
            m=sum(vals)/len(vals)
            def v(t):return x+116*(t-[0,0,.40][i])/[10,.05,.32][i]
            s+=line(x,y,v([10,.05,.72][i]),y)
            for z,t in enumerate(vals):
                s+=f'<circle cx="{v(t)}" cy="{y+(z%3-1)*4}" r="2.6" opacity=".52" fill="{C[j]}"/>'
            s+=line(v(m),y-10,v(m),y+10,C[j],2.6)+text(x+177,y+4,format(m,fmt),12.4,navy,700,'end')
        for t in [[0,5,10],[0,.025,.05],[.40,.56,.72]][i]:
            s+=text(v(t),198,str(t),11,grey)
    return svg(s,204)
def curve():
    s=''
    for j in range(4):
        s+=rect(54+149*j,4,18,4,C[j])+text(81+149*j,11,['G0 原版','G1 位移','G2 联合','G3 面积'][j],12,C[j],700,'start')
    for i,(field,lo,hi,label) in enumerate([('iou',.4,1,'水域 IoU ↑'),('vel_rmse',0,1,'速度 RMSE ↓')]):
        x=i*338+38
        s+=text(x,39,label,13,navy,700,'start')
        y=lambda t: 174-120*(t-lo)/(hi-lo)
        for t in ([.4,.6,.8,1] if i==0 else [0,.25,.5,.75,1]):
            s+=line(x,y(t),x+270,y(t))+text(x-8,y(t)+4,str(t),11,grey,400,'end')
        for t in [1,200,400,598]:
            s+=text(x+(t-1)*270/597,192,str(t),11,grey)
        for j,g in enumerate(['G0','G1','G2','G3']):
            vals=[float(r[field]) for r in read(g+'_mean_frames.csv')]
            pts=' '.join(f'{x+t*270/597:.2f},{y(v):.2f}' for t,v in enumerate(vals))
            s+=f'<polyline points="{pts}" fill="none" stroke="{C[j]}" stroke-width="1.55" stroke-linejoin="round"/>'
    return svg(s,196)
def bars():
    s=''
    for j,(field,title,limit) in enumerate([('trigger_pct','执行校正的候选时刻占比',100),('ms_call','每次模型调用的平均耗时（ms）',26)]):
        x=1+334*j
        s+=text(x,18,title,14,navy,700,'start')
        for i,row in enumerate(read(['infer_means.csv','time.csv'][j])):
            v=float(row[field]);y=36+28*i
            s+=text(x,y+12,row['group'],12,C[i],700,'start')+rect(x+32,y,214,14,'#ecf2f5')+rect(x+32,y,214*v/limit,14,C[i])+text(x+311,y+12,(f'{v:.1f}%' if j==0 else f'{v:.2f}'),13,C[i],700,'end')
    return svg(s,146)
def img(name):return 'data:image/png;base64,'+base64.b64encode((R/name).read_bytes()).decode()
if __name__=='__main__':
    for f in [network,ablation,curve,bars]:(R/(f.__name__+'.svg')).write_text(f(),encoding='utf8')
