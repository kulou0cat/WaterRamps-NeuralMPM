# NeuralMPM 流体仿真中的面积约束与按需校正

**WaterRamps 二维流体实验** ｜ [六页报告](work/paper/report.pdf) ｜ [可编辑 Word](outputs/report.docx) ｜ [完整对比动画](work/paper/WaterRamps_sim80.mp4) ｜ [复现指南](docs/reproduce.md)

当水流经过斜坡时，限制局部面积变化，能否让水体形态和运动轨迹更接近参考仿真？本项目在 NeuralMPM 的 PIC 模式下比较两种做法。一种在训练时对面积变化施加惩罚，另一种在推演中检测变形，仅在需要时校正网络预测的位移。
受限于时间和硬件条件本次实验仅训练了26轮，所以本次实验得到的结论在训练短程更具有参考价值。

![sim_80 参考轨迹与四组训练模型并排推演](outputs/preview.gif)

上图从同一条轨迹按每 6 帧抽取一帧，末尾补上第 598 帧。左起依次为参考、原版、位移、联合、面积。完整 MP4 共 42 秒，前半段展示训练消融，后半段展示推理校正。动画保留了模型的隔板穿透现象。

## 从这里开始

| 想做什么 | 入口 |
| --- | --- |
| 阅读结果 | [六页 PDF](work/paper/report.pdf) 或下载后打开 [HTML](work/paper/report.html) |
| 查看每条轨迹 | [训练消融](work/ablation/main/scenes.csv) · [推理校正](work/inference/results/main/scenes.csv) · [校正前后逐格变化](work/inference/results/repeat/cell_totals.csv) |
| 检查实验包 | 在项目根目录运行 `python run.py verify --all`，只需 Python 3.10+ 标准库 |
| 复算统计和穿透数 | 安装 NumPy 后运行 `python run.py stats` 和 `python tools/ramp.py`，无需 GPU 或 HDF5 |
| 重新训练或推演 | 按[复现指南](docs/reproduce.md)配置 PyTorch、扩展和数据集 |
| 查看补充实验 | [训练分析 HTML](work/ablation/ablation.html) · [推理分析 HTML](work/inference/report.html) · [穿透统计](outputs/sim80_crossings.csv) |

## 一、模型与对照

![预测、校正与粒子更新流程](work/word/fig2.png)

先把水粒子的位移和水体、边界密度映射到 64 × 64 网格，再用 U-Net 一次预测 8 帧位移，由 G2P 逐帧更新粒子。训练展开 4 个预测块。每次推演以前两帧初始化，闭环预测其余 598 帧，共调用网络 75 次。

- **训练期**以位移监督、面积惩罚为两个可独立开启的因素。所有组都有位置损失。位移项权重为 14.822242，面积项权重为 2436.2994，关闭时权重为 0。
- **推理期**固定 G0 的权重，仅对预测块首帧的网格位移执行至多一次梯度校正。步长为 0.1，单格校正长度上限为网格边长的 2%。G5 在校正前超限率严格大于 5% 时触发。
- **面积指标**只在中心及上下左右均有水且无边界粒子的网格中统计。面积偏差为 $e_i=|\det(I+\nabla d_i)-1|$。超限率统计 $e_i>0.016$ 的比例，平方损失为 $\max(e_i-0.016,0)^2$ 的均值。仅采样每块首帧，不能据此推断全局质量守恒。

## 二、训练消融

下表为 [sim_80–89 的等权均值](work/ablation/main/means.csv)。粗体标出本轮各指标最优均值。

| 组别 | 位置 MSE ↓ | 速度 RMSE ↓ | IoU ↑ | Chamfer ↓ | 面积超限率 ↓ | 平方损失 ×10⁶ ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 原版 | 0.022149 | 0.57908 | 0.5668 | 0.01377 | 5.025% | 8.788 |
| G1 位移 | **0.021408** | 0.55643 | **0.5893** | **0.01126** | 3.837% | 8.517 |
| G2 联合 | 0.022012 | **0.55155** | 0.5874 | 0.01204 | 1.300% | 1.204 |
| G3 面积 | 0.023824 | 0.59559 | 0.5454 | 0.01321 | **0.697%** | **0.337** |

**单独加入面积项后，超限率相对下降 86.1%，位置 MSE 却增加 7.6%。** G3 的局部面积更稳定，但主评估中水域重合度下降。加入位移监督后，G2 的速度误差最低。剔除 sim_80 会改变部分精度指标的排序，详见[逐一剔除结果](work/ablation/leave_one_out.csv)。

![每个点对应一条轨迹，竖线表示均值](work/word/fig3.png)

## 三、推理期校正

本轮用相同的 G0 权重重新推演。首轮训练消融和本轮的基线略有差异，比较时使用同轮 G0。[质量原表](work/inference/results/main/means.csv)与[计时原表](work/inference/results/timing/means.csv)来自独立运行。

| 策略 | 位置 MSE ↓ | IoU ↑ | 超限率 ↓ | 平方损失 ×10⁶ ↓ | 校正次数 / 750 | 每次网络调用耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 无校正 | 0.022448 | 0.5656 | 5.060% | 8.777 | 0 | 17.40 |
| G4 每次 | 0.022225 | 0.5722 | 5.098% | 6.361 | 750 | 23.19 |
| G5 按需 | 0.021794 | 0.5730 | 5.023% | 6.321 | 205 | 19.75 |
| G6 隔次 | 0.021824 | 0.5737 | 5.035% | 7.473 | 380 | 19.56 |

G5 相对 G0 的超限平方损失下降 28.0%。相对 G4，校正次数减少 72.7%，平均调用耗时减少 14.8%。[复跑](work/inference/results/repeat/means.csv)中 G5 相对 G0 的超限率差值由负转正。严重变形减少与轻微越界增多可以同时出现。G5 在此设备上仍慢于 G6，不能据此宣称已实现实时游戏性能。

## 四、隔板穿透与局限

![第 300 帧水粒子与累计穿越数量](outputs/sim80_ramp_crossing.png)

训练消融的 sim_80 有 1,367 个水粒子。将同一粒子的相邻帧位置连线，统计从左向右穿过隔板有限线段的不同粒子。到第 300 帧，G0 为 606 个，参考为 15 个。去掉板身两端各 0.02 后，分别为 356 和 8。该诊断只适用于这条轨迹的固定几何，不能作为所有场景的碰撞率。

四个训练组均取第 **4,680 次更新**，约 26 个缓冲区训练轮次。每轮加载 16 条轨迹并重复 20 遍，尚未覆盖完整的 1,000 条训练轨迹。这里的 G0 指本地基线实现及有限预算权重。训练不足可能影响碰撞行为，当前实验没有比较不同训练时长，无法确定穿透的单一成因。各组只有一个训练检查点，复跑衡量推演波动，不能替代不同随机种子的独立训练。

## 五、目录和实验划分

| 位置 | 内容 |
| --- | --- |
| [core](core/) | 数据装载、U-Net、P2G/G2P、推演、训练、评估 |
| [checkpoints](checkpoints/) | G0–G3 权重、状态、归一化、配置、训练日志、损失标定记录 |
| [work/ablation](work/ablation/) | 训练消融主评估、历史复核和复跑，含逐帧与逐调用 CSV |
| [work/inference](work/inference/) | 参数开发、锁定、质量实验、逐格复跑及独立计时 |
| [work/paper](work/paper/) | 报告用数据、矢量图、动画、排版代码及匿名 PDF |
| [work/word](work/word/) | 图像导出、Word 生成脚本、穿透诊断原始脚本 |
| [outputs](outputs/) | 可编辑报告、动画预览、先导实验、独立 HTML 及汇总副本 |
| [tools](tools/) | 穿透统计与 GIF 生成 |

使用 WaterRamps 的 valid 分区。sim_60–62 选择推理参数，sim_70–79 用于历史复核，sim_80–89 为主评估，sim_80–82 同时用于计时。各主评估统计对 10 条轨迹等权平均，配对区间以轨迹为单位重采样 20,000 次。重复推演不增加样本量。验证集参与过模型选择，不将这里的指标解释为独立测试集结果。

完整版保留两批主评估的全部 100 个粒子张量，以及先导实验和中途断点。精简版保留相同代码、全部主评估权重、CSV、报告、动画和 sim_80 展示数据，略去批量 NPY、先导 NPZ 与第 4,140 步中间断点。两版均不附原始 HDF5 训练集。

## 来源与说明

- 原论文为 Rochman Sharabi、Lewin 与 Louppe 的 [A Neural Material Point Method for Particle-based Emulation](https://openreview.net/forum?id=zSK81A2hxQ)，TMLR 2025。
- 基线来自 [OmerRochman/NeuralMPM](https://github.com/OmerRochman/NeuralMPM)，保留[上游 MIT 声明](LICENSE-NeuralMPM.txt)。本仓库是课程复现实验，补充了损失项、校正策略、成对统计、诊断和报告代码。
- 数据源为 [iSach/NeuralMPM](https://huggingface.co/datasets/iSach/NeuralMPM) 的 WaterRamps 子集，源自 [GNS](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html)。仓库中的参考坐标为提取和裁剪后的评估数据，保留[数据集许可文本](LICENSE-WaterRamps-Apache-2.0.txt)。
- 本项目使用 OpenAI Codex 辅助脚本编写、训练与评估执行、结果分析和报告整理。图表与动画由实验记录生成。
