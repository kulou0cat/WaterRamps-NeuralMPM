# 复现指南

以下命令在解压后的仓库根目录执行。默认使用 Python 3.10，训练记录来自 Windows、RTX 4060 Laptop GPU 和 PyTorch 2.5.1+cu121。原始结果放在 `work/` 与 `outputs/`，统一入口会将新实验写入 `runs/`，不覆盖这两处记录。重新生成报告和图片时请在副本中运行，生成脚本按原文件名写入。

## 1. 无 GPU 复核

```powershell
python run.py verify --all
python -m pip install numpy==1.26.4
python run.py stats
python tools/ramp.py
```

第一条命令检查权重、核心源码、5 组主评估或复核数据、逐帧记录、均值和全包 SHA-256。文件清单不对自身计算哈希。编辑仓库后可省略 `--all` 仅执行实验检查。`stats` 复制 CSV 和统计代码，在 `runs/stats/` 重新计算配对结果和时间汇总。重复执行时使用 `--name stats2`。`ramp.py` 输出两轮 sim_80 的几何穿越结果，原值在 [sim80_crossings.csv](../outputs/sim80_crossings.csv)。

## 2. 模型环境与数据

以下为与记录匹配的 NVIDIA CUDA 12.1 示例。在已激活的 Python 3.10 虚拟环境执行。其他平台需选择匹配的 PyTorch 与 [PyG 扩展轮子](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)。CPU 可使用对应的 CPU 版本，计时和推理策略实验依赖 CUDA。

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-index torch-scatter==2.1.2 torch-cluster==1.6.3 -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
python -m pip install -r requirements.txt
python -c "import torch,torch_scatter,torch_cluster,h5py;print(torch.__version__,torch.cuda.is_available())"
```

从 [数据集页面](https://huggingface.co/datasets/iSach/NeuralMPM/tree/main/WaterRamps) 获取 WaterRamps。也可使用 Hugging Face 的下载工具。

```powershell
python -m pip install huggingface-hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('iSach/NeuralMPM',repo_type='dataset',allow_patterns=['WaterRamps/*'],local_dir='data')"
```

如下载到压缩文件，先解压。确认目录为 `data/WaterRamps/train/sim_0.h5` 和 `data/WaterRamps/valid/sim_80.h5` 等，每个文件含 `particles` 与 `boundary`。已有数据时在 PowerShell 中设置 `$env:WATER_DATA = 'E:/datasets/WaterRamps'`，指向同时含 train 和 valid 的文件夹。仅试跑需要 valid/sim_80.h5。

## 3. 用包内检查点重新评估

```powershell
python run.py smoke
python run.py ablation --device cuda
python run.py inference
```

- `smoke` 默认在 CPU 推演 8 帧，加载 4 个训练模型并执行 7 个实验组，检查 G0 与原始 rollout 一致。可传 `--device cuda`。
- `ablation` 运行 main、prior、repeat 并重建统计表。主评估保存完整坐标与位移张量。可传 `--device cpu`。重新运行时使用新目录名，如 `--name ablation2`。
- `inference` 先在开发集选择步长与阈值，再按锁定参数完成主评估和计时。单独进程执行逐格追踪，最后复算统计与图表。原始锁定文件为 [lock.json](../work/inference/results/lock.json)。G4 的步长候选均未改善超限率，保留预设 0.1 作为对照，G5 选中阈值 0.05。
- 训练分析详见[消融字段](../work/ablation/README.md)，推理分析详见[校正字段](../work/inference/README.md)。位置与速度按粒子、时间、坐标分量计算，速度由位移除以 0.0025。IoU 使用 64 × 64 水域占据图，Chamfer 为双向最近邻欧氏距离均值的半和。
- GPU 散射运算和环境差异可能造成长时推演偏差。独立计时应避免其他 GPU 工作负载。完整复跑需为新增粒子张量预留至少 2 GB 空间。

## 4. 从头训练

```powershell
python run.py train G3 --preview
python run.py train G0
python run.py train G1
python run.py train G2
python run.py train G3
```

第一条仅打印命令。其余分别从头训练 26 个缓冲区轮次，学习率按 750 轮调度。每轮加载 16 条轨迹，重复 20 遍，通常每轮 180 次更新。逻辑批量 128，微批量 32，随机种子 42。原 G0 的计划为 750 轮，历史实验中断前完成了 28 轮，本文使用第 26 轮保存的最佳权重。统一入口用同样的调度长度将默认训练截止轮次设为 26。

- **评估权重**为 `checkpoints/G0/best.ckpt` 配合 `best.json`，以及 G1–G3 目录中的 `training_state.pt`，全部为 4,680 步。G4–G6 复用 G0，没有独立训练权重。G0 的 `training_state.pt` 为 5,040 步，不能替代本文 G0。
- **续训新实验**可运行 `python run.py train G3 --resume --epochs 62`，只从本地 `runs/train/G3/training_state.pt` 继续。历史断点已将机器路径改为相对路径，不能直接通过训练器的绝对路径一致性检查。公开的 `.pt` 重新序列化后逐张量确认模型参数一致，[映射表](../checkpoints/original-hashes.json)按原 SHA-256 到公开 SHA-256 记录变更。各阶段原始 settings 的脚本哈希可能对应移植前版本，分发版本以 SHA256SUMS 为准。
- **更换评估权重**时可设置 `$env:WATER_WEIGHTS = (Resolve-Path 'runs/train').Path`。先核对 G0/best.json 和其他组的状态都在第 4,680 步。原实验脚本故意拒绝混用步数；研究其他训练预算时应在副本中同步调整检查、权重选择与图中标签。清除该环境变量即可恢复默认。

## 5. 从记录重建插图、动画和报告

静态报告与动画的数据均在 `work/paper/data`。重建图文完整流程使用 Windows 微软雅黑、Chrome、Node.js 及 Playwright。其他系统需先处理 `media.py` 和 `cross_plot.py` 中的字体路径。Word 生成可直接使用包内 7 张 PNG，不需要安装 Microsoft Word。

```powershell
python -m pip install -r requirements-report.txt
python tools/preview.py
python work/word/cross_plot.py
python work/paper/verify_phase.py
python work/paper/media.py --movie
python work/paper/pages.py
npm install --no-save playwright
node work/paper/print.cjs
node work/word/charts.cjs
python work/word/make.py
python work/word/clean_tables.py
python work/word/plain.py
```

- `media.py` 不传 `--movie` 仅生成静态对比。完整动画每段使用 598 帧并在末帧停留 32 帧，30 fps。`preview.py` 使用相同粒子坐标另生成小型 GIF。
- `pages.py` 经 `paper.py` 调用 `charts.py`，输出 `work/paper/report.html`。PDF 位于同目录。`work/word/plain.docx` 是黑字、无底色版，对应分发的 `outputs/report.docx`。`revise.py` 为历史排版调整脚本，修订已应用，无需重复执行。
- 文字结论、图注和部分标注针对这批数据。重做独立实验后先检查 CSV，再修改报告。初期的[实验手册](experiment-plan.md)保留为过程记录，运行路径以本指南为准。

## 6. 发布

在 GitHub 新建空仓库，将终端切换到解压后包含 README.md 的目录，使用 Git 客户端推送目录内容。以下命令中的账号和仓库名需替换为实际值。切勿把包含署名原稿或其他作业的父目录一起提交。

```powershell
git init -b main
git add .
git status --short
git commit -m "Add NeuralMPM WaterRamps experiments and reproducible results"
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

两个版本中的 MP4 和展示 NPZ 都超过网页单文件上传大小，建议用 Git 客户端。日常协作可将精简版作为仓库、完整版 ZIP 作为 Release 附件。不要把两份 ZIP 本身提交到 Git 历史。参见 [GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) 和 [仓库限制](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits)。
