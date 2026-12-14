from charts import *
import json,html
identity=json.loads((R/'identity.json').read_text(encoding='utf8')) if (R/'identity.json').exists() else {}
def esc(k):return html.escape(identity.get(k,''))
style="""
@page{size:A4;margin:0}
*{box-sizing:border-box}body{margin:0;color:#142f43;background:#e9eef1;font:14.6px/1.64 'Microsoft YaHei',sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.sheet{width:210mm;height:297mm;padding:12mm 17mm 13mm;background:white;margin:8mm auto;position:relative;break-after:page}
.sheet:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;font-weight:bold;font-size:12px;letter-spacing:.5px;color:#486577}
header{border-top:3px solid #12364e;padding-top:9px;margin-bottom:21px}
header em{color:#007465;font-style:normal}footer{position:absolute;left:17mm;right:17mm;bottom:10mm;border-top:1px solid #b7ccd4;padding-top:7px;font-weight:normal;font-size:11.6px}
h1,h2,h3,p,figure{margin:0}h1{font-size:29px;line-height:1.38;letter-spacing:.2px;margin:9px 0 12px;color:#102f48}h2{font-size:25px;line-height:1.36;margin:0 0 14px}h3{font-size:17px;line-height:1.5;color:#0a675e;margin:18px 0 5px}h2 i{font-style:normal;color:#007568;font-weight:600;margin-right:13px}
p{margin:6px 0;text-align:justify;orphans:2;widows:2}strong{color:#075d55}b{font-weight:700}a{color:#00665f;text-decoration:underline;text-underline-offset:2px}
.abstract{padding:12px 16px;background:#edf6f4;border-left:3px solid #007768;margin:14px 0 15px;text-align:justify}
.meta{display:flex;align-items:center;gap:16px;color:#456071;font-size:13.5px;margin:9px 0}
.entry{min-width:112px;display:inline-block;min-height:20px;border-bottom:1px solid #99adb7;color:#17384d;text-align:center}
.url{font-size:13px;line-height:1.6}.tag{font-size:13px;color:#007469;font-weight:bold;letter-spacing:1.2px}
figure{margin:14px 0 10px}img{display:block;width:100%}.cap,figcaption{color:#4c6271;font-size:12.6px;line-height:1.56;margin:6px 0 8px;text-align:justify}
.cap b,figcaption b{color:#193c55;margin-right:9px}
.eq{background:#f1f5f8;border-left:3px solid #9ab4c3;font:italic 18px/1.42 Cambria,'Times New Roman';color:#102f46;text-align:center;padding:6px;margin:10px 0}
sub,sup{font-size:.73em;line-height:0}table{border-collapse:collapse;width:100%;font-size:13.6px;font-variant-numeric:tabular-nums;line-height:1.42;margin:6px 0 9px}
th,td{text-align:right;padding:7px 8px;border-bottom:1px solid #d7e3e8;white-space:nowrap}
th{background:#163c52;color:white;font-weight:500}td:first-child,th:first-child{text-align:left}tr:nth-child(odd) td{background:#f3f7fa}td b{color:#006c61}
.simple td,.simple th{text-align:left;white-space:normal;vertical-align:top}.simple td:first-child{white-space:nowrap;font-weight:bold;color:#224b61}.simple td{padding:7px 9px}
.tight{font-size:13.2px}.tight td,.tight th{padding:6px 7px}
.ref{font-size:12.55px;line-height:1.52;color:#344f61;margin:5px 0;padding-left:24px;text-indent:-24px;text-align:left}
.notice{font-size:12.5px;line-height:1.6;color:#465e6d;border-top:1px solid #c6d8df;margin-top:10px;padding-top:8px}
.grid{display:grid;grid-template-columns:48px 1fr;gap:6px;align-items:center}
.colhead{display:grid;grid-template-columns:repeat(5,1fr);text-align:center;font-weight:bold;font-size:12.8px;margin-bottom:5px}
.times{display:flex;justify-content:space-around;font:12px 'Microsoft YaHei';color:#496578;padding-top:4px}
.side{display:flex;flex-direction:column;align-items:center;justify-content:space-around;height:100%;color:#4e6774;font-size:12.3px}
.note{margin:12px 0;padding:8px 14px;background:#eff6f6;color:#15444b;font-size:14px}
nav{background:#183a4e;color:white;text-align:center;padding:10px;position:sticky;top:0;z-index:1}button{border:0;border-radius:4px;padding:7px 15px;background:#fff;color:#103b4e;font-weight:bold;cursor:pointer;margin-left:14px}
@media print{body{background:white}.sheet{margin:0}nav{display:none}}
"""
def table(head,rows,cls=''):
    return f'<table class="{cls}"><thead><tr>'+''.join(f'<th>{h}</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{s}</td>' for s in row)+'</tr>' for row in rows)+'</tbody></table>'
def caption(k,label):return f'<div class="cap"><b>{k}</b>{label}</div>'
def fig(k,s,label):return f'<figure>{s}<figcaption><b>图 {k}</b>{label}</figcaption></figure>'
def page(i,title,s):
    return f'<section class="sheet"><header><span>深度学习课程设计　 /　 2026 秋季</span><em>NeuralMPM　·　WaterRamps</em></header><main>'+ (f'<h2><i>{i-1:02}</i>{title}</h2>' if i>1 else '')+s+f'</main><footer><span>流体仿真　 /　 {title}</span><span>{i:02}　/　06</span></footer></section>'
def th(labels):return '<div class="colhead">'+''.join(f'<span style="color:{c}">{t}</span>' for c,t in zip([navy]+C,labels))+'</div>'
def qrows(fn,train=True):
    fields=['pos_mse','vel_rmse','iou','chamfer','area_pct','hinge_post']
    rr=read(fn);result=[]
    for j,r in enumerate(rr):
        group=[['G0　原版','G1　位移','G2　联合','G3　面积'],['G0　原版','G4　每次','G5　按需','G6　隔次']][0 if train else 1][j]
        row=[f'<span style="font-weight:bold;color:{C[j]}">{group}</span>']
        for k,n in zip(fields,[6,5,4,5,3,3]):
            vals=[float(b[k]) for b in rr];v=vals[j]
            s=f'{v*(1e6 if k=="hinge_post" else 1):.{n}f}'+('%' if k=='area_pct' else '')
            row.append(f'<b>{s}</b>' if v==(max(vals) if k=='iou' else min(vals)) else s)
        result.append(row)
    return table(['模型','位置 MSE ↓','速度 RMSE ↓','IoU ↑','Chamfer ↓','超限率 ↓','损失 ×10⁶ ↓'],result,'tight')
repo='https://github.com/OmerRochman/NeuralMPM'
home=f'<a href="{esc("url")}">本次实验代码</a>　·　' if esc('url') else ''
doc='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>NeuralMPM 流体仿真中的面积约束与按需校正</title><style>'''+style+'''</style></head><body><nav><button onclick="window.print()">打印报告</button></nav>'''
doc+=page(1,'研究问题与数据',f"""
<div class="tag">AI FOR SCIENCE　 /　 计算机图形学</div>
<h1>NeuralMPM 流体仿真中的面积约束与按需校正</h1>
<div class="meta"><span>WaterRamps 实验报告</span><span>公开版</span><span>2026 年 12 月</span></div>
<div class="url">{home}基线代码　<a href="{repo}">github.com/OmerRochman/NeuralMPM</a>　 ·　 <a href="https://huggingface.co/datasets/iSach/NeuralMPM">WaterRamps 数据集</a></div>
<div class="abstract"><strong>摘要　</strong>流体内部的局部面积变化越小，预测出的水流就越接近参考轨迹吗？本文在 WaterRamps 上比较训练期面积惩罚与推理期按需位移校正。对 10 条轨迹各预测 598 帧后，单独加入面积损失将超限率从 5.025% 降至 0.697%，但位置均方误差增加 7.6%。按需校正使超限平方损失比同期原版降低 28.0%，超限率却没有稳定下降。逐格追踪表明，校正缓解了严重变形，也使部分接近阈值的网格轻微越界。</div>
<h3>研究动机</h3>
<p>在游戏水流经过斜坡的场景里，玩家能看到水面高度、回流和水花。即使粒子在水域内部交换位置，水面轮廓也可能相近。反过来，运动衰减过快的水体也可能很少发生局部压缩。只看粒子误差或面积变化，都可能遗漏一类失真。</p>
{fig(1,'<img src="'+img('strip.png')+'"><div class="times">'+''.join(f'<span>第 {t} 帧</span>' for t in [25,125,225,325,425,525])+'</div>','WaterRamps 验证轨迹 sim_80。蓝点为水粒子，深灰色为容器与斜坡。帧号从第一个预测目标起算。')}
<p>据此，本文检验面积约束对局部变形、粒子误差和水域重合度的影响，并比较按需校正与固定频率校正的耗时，判断减少校正次数能否为实时应用节省计算预算。</p>
<h3>实验设计与数据划分</h3>
<p>采用 NeuralMPM 的粒子到网格框架<sup>[1,2]</sup>，使用源自 GNS 的二维 WaterRamps 数据<sup>[3,4]</sup>。训练池含 1,000 条轨迹，按缓冲区分批读取。验证目录中的轨迹按用途划分如下。</p>
{table(['用途','轨迹编号','分析目的'],[['选择校正参数','60–62','固定步长与触发阈值'],['历史复核','70–79','检验训练阶段的结论是否随场景改变'],['主评估','80–89','逐场景配对比较，另起进程重复推演'],['性能测试','80–82','在主评估子集上独立计时']],'simple tight')}
<p class="cap">共 20 条不同的评估轨迹。以前两帧初始化，随后闭环推演。复跑与计时不增加样本数。</p>""")
doc+=page(2,'算法框架与实现',f"""
<p>NeuralMPM 将粒子位置与位移映射到固定网格，再由卷积网络预测网格上的更新量<sup>[1]</sup>。本文沿用 PIC 模式，比较学习到的约束与推理时的即时修正。</p>
{fig(2,network(),'闭环推演流程。深蓝色为原始路径，绿色为可选校正。训练期与推理期分别改变网络参数和预测位移。')}
<h3>局部面积如何度量</h3>
<p>对网格位移场 <i>d</i>，一步映射为 <i>x′ = x + d(x)</i>。在内部网格用中心差分估计位移梯度，以映射的雅可比行列式度量二维局部面积比。中心和上下左右四个格子均有水、且无边界粒子时，才将中心格计入有效集合 Ω。设有效格数为 <i>N</i>，面积偏差容差 ε = 0.016。</p>
<div class="eq">e<sub>i</sub> = | det(I + ∇d<sub>i</sub>) − 1 |　　 L<sub>area</sub> = (1/N) ∑<sub>i∈Ω</sub> max(e<sub>i</sub> − ε, 0)²</div>
<p>超限率 <i>r</i> 统计 <i>e<sub>i</sub> &gt; ε</i> 的格子占比，平方损失另计超出阈值的幅度。两者只衡量内部局部变形，无法单独证明全局质量守恒。每个预测块只对首帧计算面积项，598 帧共采样 75 次。</p>
<h3>训练期与推理期的两种干预</h3>
<p><strong>训练期。</strong>保留原版位置损失，分别启用位移误差项和面积项。位移误差由相邻帧位置误差作差得到。按代码中的归一化与缩放，位移项权重取 14.822242，面积项权重取 2436.2994，关闭时置零。</p>
<p><strong>推理期。</strong>冻结原版网络，反归一化后仅对预测块首帧的网格位移求导。满足触发条件时执行一次下式更新，再按原流程插值回粒子。其余七帧沿用该次网络输出，并在更新后的位置采样。</p>
<div class="eq">d* = d − α h² N ∇<sub>d</sub> L<sub>area</sub>　　 h = 0.84 / 64</div>
<p class="cap">因子 <i>N</i> 抵消均值带来的梯度缩放。每格修正向量长度限制为 0.02<i>h</i>，以控制单步扰动。该操作是局部损失下降步骤，不保证得到无散度场。</p>
<h3>训练与运行环境</h3>
<p>使用 RTX 4060 Laptop GPU、PyTorch 2.5.1 与 CUDA 12.1。U-Net 宽度 64、深度 4，训练时连续展开 4 个预测块。Adam 的初始学习率为 0.001，逻辑批量 128，微批量 32。四组均取第 4,680 次更新的权重，归一化统计量一致。</p>""")
doc+=page(3,'训练期的 2 × 2 消融实验',f"""
<p>以位移监督和面积惩罚为两个因素。各组保留位置损失。G1 加位移项，G3 加面积项，G2 同时加入两项。比较 G3 与 G0、G2 与 G1 时，只改变是否加入面积项。</p>
{caption('表 1','主评估集的等权均值。箭头标出更优方向，粗体为该列均值最佳。损失指超限平方损失。')}
{qrows('train_means.csv')}
<p class="cap">位置 MSE 与速度 RMSE 按水粒子、时间和两个坐标分量计算，速度由单帧位移除以 0.0025 得到。IoU 为 64 × 64 水域占据图的交并比。Chamfer 取双向最近邻欧氏距离均值的半和。</p>
{fig(3,ablation(),'每个圆点代表一条轨迹，短竖线为 10 条轨迹的算术均值。超限率的组间分离比位置误差和 IoU 更清晰。')}
<h3>面积惩罚的作用能否单独识别？</h3>
<p>G3 比 G0 的超限率低 <strong>4.328 个百分点</strong>，相对降幅为 86.1%。已有位移监督时，G2 比 G1 低 2.537 个百分点。两项配对比较在主评估和历史复核的全部 20 条轨迹上均得到同方向结果。只比较四组共同判定为水域内部的格子时，主评估的 G0 与 G3 超限率仍由 4.196% 降至 0.503%。</p>
<h3>减少局部变形是否改善了整体预测？</h3>
<p>G3 相对 G0 仅在 7/20 条轨迹上降低位置误差，在 4/20 条上提高 IoU。主评估最后 100 帧，G3 的速度平方和与参考值之比平均仅为 0.252。运动衰减与变形减小的因果关系仍待验证。</p>
<p>G2 比 G3 多了位移监督，主评估中 9/10 条轨迹的 IoU 提高，10 条的超限率均上升。</p>
<div class="note"><strong>稳健性检查　</strong>逐一剔除一条轨迹，G3 的超限率始终最低。但剔除 sim_80 后，位置和速度误差最低的组分别从 G1、G2 变为 G0。</div>""")
