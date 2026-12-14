# WaterRamps · G0–G3 消融实验

先打开 ablation.html。main 为 sim_80–89，prior 为 sim_70–79，repeat 是新进程重新运行 sim_80–89。共 20 条不同轨迹、120 次 598 帧闭环推演。三组评估目录独立保存，复跑不作为额外轨迹合并。

## 数据字典

- means.csv 是场景等权均值，scenes.csv 逐场景给出全程指标。area_pct、common_area_pct 和 coverage_pct 的单位为百分数，IoU 和速度平方比均为小数。cells 是跨 75 次调用累加的有效格数。hinge_post 表示本组预测场上的平均超限平方惩罚，没有额外推理校正。late_gap 是最后 100 帧的速度平方比与 1 的绝对偏差。
- paired.csv 为对照组差值汇总，scene_deltas.csv 是每条轨迹的差值。p025 和 p975 是按完整场景配对重采样的区间端点。improved 用严格不等号计数，无明确优劣方向的项目留空。
- phases.csv 分为第 1–100、101–498 和 499–598 帧。G*_mean_frames.csv 是曲线数据。G*_编号_frames.csv 是每帧指标。G*_编号_calls.csv 的每行对应一次网络调用的首帧，包含自身、四组共同区域的有效格数和超限格数。
- leave_one_out.csv 为主评估依次去掉一个场景的均值，repeat_deltas.csv 为相同权重跨进程复跑减主评估的逐场景差异。

复现入口及路径见[项目说明](../../README.md)。
