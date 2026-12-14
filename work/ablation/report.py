from summary import *
import base64
def table(labels,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in labels)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(i)+'</td>' for i in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def pic(f,caption):
    return '<figure><img alt="'+caption+'" src="data:image/png;base64,'+base64.b64encode((ROOT/(f+'.png')).read_bytes()).decode()+'"><figcaption>'+caption+'</figcaption></figure>'
names=['G0　原版','G1　位移','G2　联合','G3　面积']
def main_table(name):
    ids,D=get(ROOT/name)
    fields=['pos_mse','vel_rmse','area_pct','common_area_pct','iou','chamfer','late_v2_ratio']
    rows=[[n] for n in names]
    for key,dec in zip(fields,[6,5,3,3,4,6,3]):
        m=D[key].mean(1)
        for i,v in enumerate(m):
            s=f'{v:.{dec}f}'+('%' if 'pct' in key else '')
            if key!='late_v2_ratio' and (v==m.max() if key=='iou' else v==m.min()):s='<b>'+s+'</b>'
            rows[i].append(s)
    return table(['模型','位置 MSE ↓','速度 RMSE ↓','超限率 ↓','共同区超限率 ↓','IoU ↑','Chamfer ↓','后段速度平方比'],rows)
def pairs():
    by={(r['contrast'],r['metric']):r for r in csv.DictReader((ROOT/'main/paired.csv').open(encoding='utf-8-sig'))}
    rows=[]
    for k,label in [('G3-G0','只加面积项'),('G2-G1','已有位移项，再加面积项'),('G2-G3','已有面积项，再加位移项'),('G1-G0','只加位移项'),('G2-G0','两项都加')]:
        row=[label,k]
        for m in ['area_pct','pos_mse','vel_rmse','iou','chamfer']:
            r=by[k,m]
            row.append(f"{float(r['mean']):+.5f} <small>({r['improved']}/10)</small>")
        rows.append(row)
    return table(['操作','相减顺序','超限率 / 百分点','位置 MSE','速度 RMSE','IoU','Chamfer'],rows)
def param():
    return table(['主评估对比','面积超限率 / 百分点','位置 MSE','速度 RMSE','IoU'],[
        [name]+[f"{float(r['mean']):+.5f}<br><small>[{float(r['p025']):+.5f}, {float(r['p975']):+.5f}]</small>" for r in csv.DictReader((ROOT/'main/paired.csv').open(encoding='utf-8-sig')) if r['contrast']==key and r['metric'] in ['pos_mse','vel_rmse','area_pct','iou']][2:3]+[f"{float(r['mean']):+.5f}<br><small>[{float(r['p025']):+.5f}, {float(r['p975']):+.5f}]</small>" for r in csv.DictReader((ROOT/'main/paired.csv').open(encoding='utf-8-sig')) if r['contrast']==key and r['metric'] in ['pos_mse','vel_rmse','iou']] for key,name in [('area_main','面积项平均效应'),('disp_main','位移项平均效应'),('interaction','两项交互效应')]])
header="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WaterRamps · 训练期损失消融</title>
<style>
body{margin:0;color:#18364a;background:#f3f6f8;font:16px/1.82 'Microsoft YaHei',sans-serif}article{background:white;max-width:1120px;margin:0 auto;padding:50px 5vw 72px}header{border-top:5px solid #0b776e;padding-top:18px}h1{font-size:clamp(26px,4vw,38px);line-height:1.36;margin:12px 0}h2{font-size:22px;margin:38px 0 12px;border-top:1px solid #c7d9df;padding-top:20px}h3{font-size:17px;margin:22px 0 4px}
.tag,b,strong{color:#006a64}.tag{letter-spacing:.1em;font-size:13px;font-weight:bold}p{margin:10px 0 14px}.lead{font-size:18px}aside{padding:14px 21px;background:#eaf6f3;border-left:4px solid #12776c;margin:18px 0}small,figcaption,.note{font-size:13px;color:#566e7b}.scroll{overflow-x:auto;margin:15px 0}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:9px;border-bottom:1px solid #dce5e9}th{background:#153b4e;color:white;font-weight:normal}tr:nth-child(even){background:#f4f8f9}td:first-child,th:first-child{text-align:left}figure{margin:25px 0}img{width:100%;height:auto}figcaption{text-align:center}@media print{article{padding:0}body{font-size:11pt}table{font-size:8pt}figure,table,aside{break-inside:avoid}h2,h3{break-after:avoid}.scroll{overflow:visible}th,td{padding:4px}*{print-color-adjust:exact}}</style></head><body><article>"""
ids,main=get(ROOT/'main');_,rep=get(ROOT/'repeat')
diffs=[]
for g,n in enumerate(names):
    row=[n]
    for k in ['pos_mse','vel_rmse','area_pct','iou','chamfer']:
        d=rep[k][g]-main[k][g]; row.append(f'{np.mean(d):+.6f}')
    diffs.append(row)
save(ROOT/'repeat_deltas.csv',[dict(group=g,scene=i,**{k:rep[k][j,t]-main[k][j,t] for k in metrics}) for j,g in enumerate(groups) for t,i in enumerate(ids)])
loo=[]
for idx,id_ in enumerate(ids):
    for j,g in enumerate(groups):
        loo.append(dict(excluded=id_,group=g,**{k:np.delete(v[j],idx).mean() for k,v in main.items()}))
save(ROOT/'leave_one_out.csv',loo)
body=f"""
<header><div class="tag">NEURALMPM　/　WATERRAMPS　　2 × 2 消融实验　　2026.12.13</div>
<h1>面积约束减少了局部变形超限，<br>但粒子轨迹和水域形态并未同步改善</h1>
<p class="lead">在两批共 20 条不同轨迹中，G3 相对 G0 的面积超限率全部下降，位置误差仅在 7 条下降，水域重合度仅在 4 条上升。已有位移监督时再加面积项，20 条轨迹的超限率也都下降。</p></header>
<aside><strong>如何选择对照组</strong>　研究面积约束本身，比较 G3 与 G0。研究形态与面积的折中，比较 G2 与 G1。后续推理校正以 G0 为起点，优先与 G3 对照，避免把位移监督一起带入比较。</aside>
<h2>01　主评估 · sim_80–89</h2>
<p>每组取第 4,680 次参数更新后的模型，按相同初始状态连续预测 598 帧。四组都保留位置损失。G1 加位移项，G3 加面积项，G2 同时加入两项。每条轨迹先计算全程指标，再对 10 条轨迹等权平均。</p>
{main_table('main')}
<p class="note">绿色粗体标记该批均值最优者，不代表差异显著。后段速度平方比以 1 为参考，对低速场景敏感，不按大小排名。两列超限率分别取各组内部水域和四组共同内部水域。</p>
<h3>面积项是否有效？</h3>
<p>G3 相对 G0 从 5.025% 降至 0.697%，下降 4.328 个百分点，相对降低 86.1%。四组共同水域内也从 4.196% 降到 0.503%。共同区域平均只覆盖各组内部有效格的 39%–46%，因此同时保留两种口径。</p>
<h3>整体预测是否随之改善？</h3>
<p>在主评估中，G3 的位置 MSE 上升 7.6%，水域 IoU 降低 0.0214。G3 最后 100 帧的速度平方比均值为 0.252，旧场景为 0.272。较弱的后期运动与较低的超限率同时出现，值得检查运动衰减。当前对照不能确定二者的因果关系。</p>
<p>G2 相对 G3 的 IoU 在 9/10 条轨迹上升、速度误差在 8/10 条下降，代价是全部 10 条轨迹面积超限率上升。若以游戏水流外观为目标，G2 可作为兼顾形态与面积的候选。没有哪组能在两批场景上同时取得所有指标的最佳均值。</p>
{pic('by_scene','图 1　同一场景内直接比较四组模型。共同区域的比较固定了各组统计位置。')}
<h2>02　逐场景配对与交互效应</h2>
{pairs()}
<p class="note">差值为前组减后组，括号内为改善场景数。IoU 越高越好，其余指标越低越好。超限率的差值以百分点计。</p>
{param()}
<p>面积项平均效应取 (G3−G0) 和 (G2−G1) 的均值。位移项同理，比较 G1−G0 和 G2−G3。交互效应为 (G2−G1)−(G3−G0)。在主评估中，已有位移项时，面积项带来的超限率绝对降幅从 4.328 缩至 2.537 个百分点。这个结果也可能与起点较低有关，无法单凭它推断训练梯度冲突。</p>
<p class="note">方括号为按场景配对的 95% bootstrap 百分位区间，随机种子 42，重采样 20,000 次。仅描述当前 10 条轨迹的抽样不确定性。每种训练配置只有一个检查点，区间不包含重新训练的方差，也未作多重比较校正。</p>
<h3>单个场景会改变精度排名吗？</h3>
<p>依次去掉一条主评估轨迹，检查剩余九条的均值。以 sim_80 为例，暂时去掉它后，位置 MSE 最低的模型从 G1 变为 G0，速度 RMSE 最低的模型从 G2 变为 G0。G3 的面积超限率在全部十次检查中仍然最低。主表保留所有场景，逐次检查结果见数据包的 leave_one_out.csv。</p>
<h2>03　误差随时间如何变化</h2>
{pic('curves','图 2　各时刻先在场景间平均，再按时间分段显示。全程速度 RMSE 按全部帧的误差平方计算，不能由曲线简单求平均。')}
<p>以主评估的水域 IoU 为例，前 100 帧 G0 为 0.845，G2 为 0.830。最后 100 帧 G0 降至 0.494，G2 为 0.584。G2 的后期优势不能外推至所有时段。下图按实验前选定的首条轨迹展示，不能代表全部场景。</p>
{pic('example','图 3　sim_80 的水粒子与斜坡边界。第 598 帧，参考水体在斜坡左侧仍有明显堆积，各模型均未完整复现这一形态。')}
<h2>04　历史场景复核 · sim_70–79</h2>
{main_table('prior')}
<p>旧场景中 G0 的位置、速度、IoU 和 Chamfer 均值最好。相比 G0，G2 的位置 MSE 在旧场景增加 0.001970，在主评估降低 0.000137。两批排名变化说明预测精度依赖场景。原先的 6.25% 和 2.17% 来自另一轮评估，模型集合、有效网格与执行设备不同，此表采用本次统一重跑的口径。</p>
<h2>05　跨进程复跑 · sim_80–89</h2>
<p>原版和联合约束的位置误差次序在复跑中反转。第一次 G2 比 G0 低 0.000137，第二次高 0.000185，因此不宜声称联合约束稳定改善位置预测。相比之下，G3 的面积超限率从首次的 0.697% 变为 0.700%，两次均为最低。</p>
{main_table('repeat')}
<h3>第二次运行减去主评估均值</h3>
{table(['组别','位置 MSE','速度 RMSE','超限率 / 百分点','IoU','Chamfer'],diffs)}
<p>相同权重在独立进程下重新推演。G3 相对 G0 的面积超限率在复跑的 {int((rep['area_pct'][3]<rep['area_pct'][0]).sum())}/10 条轨迹下降。两次运行差异反映推演的数值波动，不能当作不同训练种子或额外独立样本。主表固定使用第一次运行，避免按复跑成绩选择结果。</p>
<h2>06　实验口径与限制</h2>
<ul><li>原项目 PIC 推演，64 × 64 网格，U-Net 宽 64、深 4。位移权重 14.822242，面积权重 2436.2994，未启用的项为零。已核对四组归一化均值和标准差一致。</li>
<li>使用 valid 目录下两批轨迹。用原始前两帧得到初始状态，此后不再输入真实轨迹。75 次调用每次输出 8 帧，截取前 598 帧。每次调用仅用首帧位移场评估面积，共 75 个时刻。</li>
<li>中心及四邻格均有水且无边界时计入内部格。面积超限为 |det(I+∇d)−1| &gt; 0.016。每条轨迹汇总超限格数除以有效格数。该指标衡量局部映射变形，不能证明严格不可压缩或全局质量守恒。</li>
<li>位置 MSE 和速度 RMSE 按水粒子及 xy 分量计算。速度为状态位移除以 0.0025。IoU 为 64 × 64 水粒子占据网格的交并比。Chamfer 为双向最近邻欧氏距离均值的半和，不平方。后段速度平方比为最后 100 帧预测与真实速度平方和之比。</li>
<li>执行环境为 RTX 4060 Laptop GPU，PyTorch 2.5.1+cu121。使用原项目 simulation.rollout 与配套的评估函数。此实验只比较 G0–G3；未测试推理校正、交互延迟或实时帧率。所用轨迹均来自验证集，结论限于所评估的场景与权重。</li></ul></article></body></html>"""
(ROOT/'ablation.html').write_text(header+body.replace('；未测试','。未测试'),encoding='utf8')
