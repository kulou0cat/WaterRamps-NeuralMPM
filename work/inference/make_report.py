"""Generate the local report for the recorded run. Text interprets this fixed set of observations."""
from analysis import *
import base64,shutil,zipfile
def table(labels,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in labels)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(i)+'</td>' for i in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def pic(f):
    return '<figure><img alt="'+f+'" src="data:image/png;base64,'+base64.b64encode((base/(f+'.png')).read_bytes()).decode()+'"></figure>'
def fmt(r,k,n=4,s=1):return f'{float(r[k])*s:.{n}f}'
def percent(r,k,n=3):return fmt(r,k,n)+'%'
dev=read(root/'dev/means.csv');main=read(root/'main/means.csv');rep=read(root/'repeat/means.csv');time=read(root/'timing/means.csv')
cells=read(root/'repeat/cell_totals.csv')
same=read(root/'main/same_step.csv')
paired=read(root/'main/paired.csv')
lock=json.loads((root/'lock.json').read_text())
assert lock['alpha']==.1 and lock['tau']==.05
old=read(root/'training_means.csv')
prev=read(root/'training_scenes.csv')
def quality(rows):
    return table(['组别','位置 MSE ↓','速度 RMSE ↓','IoU ↑','Chamfer ↓','超限率 ↓','平方损失 ×10⁶ ↓','触发率'],[
        [r['group'],fmt(r,'pos_mse',6),fmt(r,'vel_rmse',5),fmt(r,'iou',5),fmt(r,'chamfer',6),percent(r,'area_pct'),fmt(r,'hinge_post',3,1e6),percent(r,'trigger_pct',1) if 'trigger_pct' in r else '—'] for r in rows])
def ci(k):
    r=next(r for r in paired if r['pair']=='G5-G0' and r['metric']==k)
    scale=1e6 if k=='hinge_post' else 1
    return [fmt(r,v,6,scale) for v in ['mean_delta','ci025','ci975']]+[r['improved']+'/10']
comp=table(['G5 减 G0','平均差','区间下限','区间上限','改善场景'],[[label]+ci(k) for k,label in [('pos_mse','位置 MSE'),('vel_rmse','速度 RMSE'),('iou','IoU'),('chamfer','Chamfer'),('area_pct','超限率 / 百分点'),('hinge_post','平方损失 ×10⁶')]])
ds=table(['方案','步长 α','阈值 τ','位置 MSE','IoU','超限率','平方损失 ×10⁶','触发率'],[
[r['group'],r['alpha'] if r['group']!='G0' else '—',percent({'t':float(r['tau'])*100},'t',0) if r['group']=='G5' else '—',fmt(r,'pos_mse',6),fmt(r,'iou'),percent(r,'area_pct'),fmt(r,'hinge_post',3,1e6),percent(r,'trigger_pct',1)] for r in dev])
ts=table(['方法','sim_80','sim_81','sim_82','毫秒 / 调用','摊销毫秒 / 帧','相对原版耗时'],[[r['group']]+[fmt(r,k,2) for k in ['sim80','sim81','sim82','ms_call']]+[fmt(r,'ms_frame',3),f"{float(r['vs_G0_pct']):+.1f}%"] for r in time])
cs=table(['方法','执行次数','校正前超限','恢复正常','新增超限','校正后超限','新增且 ≤1.7%','偏差 >3.2% 前 → 后'],[[r[k] for k in ['group','executions','before','resolved','new','after','new_to_017']]+[r['above_032_before']+' → '+r['above_032_after']] for r in cells])
sr=table(['方法','执行次数','损失下降','损失降低但超限格增多','超限率变化 / 百分点','平方损失降幅'],[[r[k] for k in ['group','executions','calls_hinge_lower','calls_hinge_lower_and_bad_more']]+[fmt(r,'avg_pct_delta',4),percent(r,'avg_hinge_drop_pct',2)] for r in same[1:]])
r=cells[1]
assert r['group']=='G5'
header="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WaterRamps · 推理校正与实时开销</title>
<style>
body{margin:0;color:#18364a;background:#f3f6f8;font:16px/1.82 'Microsoft YaHei',sans-serif}article{background:white;max-width:1120px;margin:0 auto;padding:50px 5vw 72px}header{border-top:5px solid #0b776e;padding-top:18px}h1{font-size:clamp(26px,4vw,38px);line-height:1.36;margin:12px 0}h2{font-size:22px;margin:38px 0 12px;border-top:1px solid #c7d9df;padding-top:20px}h3{font-size:17px;margin:22px 0 4px}
.tag,b,strong{color:#006a64}.tag{letter-spacing:.1em;font-size:13px;font-weight:bold}p{margin:10px 0 14px}.lead{font-size:18px}aside{padding:14px 21px;background:#eaf6f3;border-left:4px solid #12776c;margin:18px 0}small,.note{font-size:13px;color:#566e7b}.scroll{overflow-x:auto;margin:15px 0}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:9px;border-bottom:1px solid #dce5e9}th{background:#153b4e;color:white;font-weight:normal}tr:nth-child(even){background:#f4f8f9}td:first-child,th:first-child{text-align:left}figure{margin:25px 0}img{width:100%;height:auto}@media print{article{padding:0}body{font-size:11pt}table{font-size:8pt}figure,table,aside{break-inside:avoid}h2,h3{break-after:avoid}.scroll{overflow:visible}th,td{padding:4px}*{print-color-adjust:exact}}</style></head><body><article>"""
body=f"""
<header><div class="tag">NEURALMPM　/　WATERRAMPS　　推理期校正实验　　2026.12.13</div>
<h1>按需校正减轻了局部面积失真，<br>超限网格的比例却没有稳定下降</h1>
<p class="lead">在 10 条轨迹上，G5 比原版的平均超限平方损失低 28.0%，但超限率只从 5.060% 降到 5.023%。G5 用掉 G4 约四分之一的校正次数，耗时比 G4 少 14.8%，比原版多 13.5%。</p></header>
<aside><strong>面向游戏物理的选择</strong>　严格限制计算开销时，G0 耗时最短。允许少量额外计算、希望减轻严重变形时，可以继续评估 G5。若主要关注水域位置和轮廓，较简单的 G6 已有相近表现。当前数据不支持按需触发在所有指标上优于固定低频校正。</aside>
<h2>01　同一原版模型的四种推演策略</h2>
<p>使用第 4,680 步的 G0 权重，网络每次预测 8 帧网格位移，只允许校正其中第一帧。G0 直接推演，G4 每次都校正，G5 在当前内部水域超限格比例大于 5% 时校正，G6 每隔一次调用校正。每条轨迹从前两帧初始化，连续推演 598 帧，每组共 750 个候选时刻。下表为 sim_80–89 的场景等权均值。</p>
{quality(main)}
<p class="note">超限率以各组自身水域内部格为分母，按 75 个候选时刻累计。平方损失列已放大一百万倍，便于阅读。IoU 为水粒子占据区域的交并比，Chamfer 为双向最近邻欧氏距离均值的半和。</p>
{pic('quality')}
<h3>有多少场景支持改善？</h3>
{comp}
<p>G5 的平方损失在 10 条轨迹上全部下降，超限率仅 3 条下降。位置 MSE 的平均降幅约为 2.9%，但配对差区间包含零。IoU 平均上升 0.00742，不能据此直接推断主观观感提高。</p>
<p class="note">按场景进行 20,000 次配对 bootstrap，报告 95% 百分位区间，随机种子 42。只反映这批场景的抽样波动，不包含训练种子差异，未做多重比较校正。</p>
<h2>02　为什么损失和超限率会反向变化？</h2>
<p>令 e = |det(I + ∇d) − 1|。超限率计算 e &gt; 0.016 的网格比例，平方损失计算 max(e − 0.016, 0)² 的均值。很严重的超限对损失贡献大，而刚过线的网格和严重超限的网格在计数时权重一样。</p>
<h3>主评估中，直接比较同一个网格位移场的校正前后</h3>
{sr}
<p>G5 的 205 次操作全部降低了当步平方损失。其中 71 次超限格数反而增加。上表按相同路径、相同内部格判断即时影响。第一节比较独立的全程推演，后续状态不同，所以两种差值可以方向相反。</p>
<h3>复跑时逐格追踪哪些格跨过了阈值</h3>
{cs}
<p>复跑的 G5 触发了 {r['executions']} 次。在已触发的时刻，有 {r['resolved']} 个网格时次回到容差内，但有 {r['new']} 个新超限，其中 {r['new_to_017']} 个偏差在 1.6% 至 1.7% 之间。偏差大于 3.2% 的网格时次从 {r['above_032_before']} 变为 {r['above_032_after']}。这说明校正确实会改变阈值附近的分布。</p>
<p class="note">每个网格在不同时刻分别计数，统计限于执行校正的时刻。表内满足“校正前 − 恢复正常 + 新增超限 = 校正后”。1.7% 和 3.2% 仅用于事后诊断，不参与筛选。不同组的触发次数不同，避免直接比较跨组原始计数。</p>
<h2>03　校正频率与耗时</h2>
{ts}
<p>前三列为每次网络调用的平均毫秒数。三条场景上 G5 均比 G4 耗时少。但 G5 相对 G6 平均每调用多用约 0.19 毫秒，两个场景较慢、一个较快。仅凭这一差距不能断言谁在其他环境下更快。G5 需要检测超限并判断是否执行，实际耗时不与校正次数成正比。</p>
{pic('timing')}
<p class="note">RTX 4060 Laptop GPU，PyTorch 2.5.1+cu121。三条轨迹、四个方法各完整预热一轮，再轮换顺序计时三轮，CUDA 前后同步。每场景取三轮中位数，最后等权平均。含初始化构网、模型、检测与校正、粒子更新与反馈。排除数据加载、结果保存、绘图和指标计算。每段耗时除以 75 或 598 获得摊销时间，未测交互响应、尾延迟或渲染帧率。</p>
<h2>04　与训练期方案衔接</h2>
<p>下表来自上一轮同一批验证场景的训练期消融。两轮均以第 4,680 步为基准，保留各自 G0，避免把跨运行波动计入方法收益。</p>
{quality(old)}
<p>在训练期单独加入面积损失的 G3 相对当轮原版把超限率从 5.025% 降到了 0.697%，但 IoU 也从 0.5668 降到 0.5454。推理期按需校正保留较高的形态重合度，却未稳定解决超限频率问题。二者更新的变量、强度和次数都不同，结论只适用于所测配置。</p>
<h2>05　参数选择与复跑</h2>
<h3>开发轨迹 sim_60–62</h3>
{ds}
<p>G4 三个步长均未降低相对 G0 的超限率，按事前约定采用 α = 0.10。此值仅为预设对照。G5 要求相对 G0 的位置 MSE 上升不超过 5%，IoU 绝对下降不超过 0.01，且超限率不高于 G4 超过 0.2 个百分点。1% 和 5% 通过，选择触发较少的 5%。10% 的 IoU 下降约 0.01016，超过限制。</p>
<h3>独立进程复跑 sim_80–89</h3>
{quality(rep)}
<p>复跑时，G5 相对 G0 的超限率差值从 −0.037 变为 +0.136 个百分点，两次都只有 3/10 条轨迹下降。平方损失则在两次运行的每条轨迹上都低于 G0，平均降幅分别为 28.0% 与 23.4%。因此，稳定观察到的是超限程度减轻。G5 和 G6 的 IoU 排名也在复跑时发生了变化。</p>
<p>主表固定使用第一次运行。复跑检验数值波动，不能作为额外十条独立轨迹。这批轨迹已用于训练期消融，均来自验证目录。</p>
<h3>实现边界</h3>
<p>中央差分使用 h = 0.84/64，内部格要求中心和四邻均有水且无边界。网络参数冻结，仅更新首帧网格位移，Δd = −αh²N∇L，N 为有效格数，每格向量长度最多为 0.02h。随后调用原项目 G2P 和状态反馈。局部面积惩罚无法保证严格不可压缩。实验未重新训练或接入游戏引擎。</p>
</article></body></html>"""
(base/'report.html').write_text(header+body,encoding='utf8')
