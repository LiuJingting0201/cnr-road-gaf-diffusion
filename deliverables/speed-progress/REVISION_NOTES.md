# 阶段报告修订与核验清单

2026-11-30。报告沿用已锁定的模型、生成样本和匹配规则。本次重算展示数值、核对实现并修订解释。

| 位置 | 主要修改 | 仓库内核验依据 |
|---|---|---|
| 第 1 页，数据与模型 | 列明每类和总样本量、两个时间索引、U-Net 结构、条件与零输入占位分支。两个分支每批共同反传，系数按实现写为条件预测加三倍分支差。 | `experiments/difftraj/five_class_train.py` 的 VehicleDiffTraj.forward 和 train，`docs/results/velocity-class-control/velocity-manifest.json`。上游结构与超参数见下方固定版本。 |
| 第 2 页，表示与目标 | 增加模型接口对照，给出噪声 MSE、原生速度辅助损失、积分终点损失以及评价公式，区分米、秒、网格宽度与标准化模型空间。 | `experiments/difftraj/five_class_train.py`、`velocity_difftraj.py`、`five_class_evaluate.py`（后两者在同目录） |
| 第 3 页，速度与训练预算 | 明确实际采样时的速度分位数能量、梯度归一化和端点掩码。列明 200,000 条训练样本下两种更新次数的推导，使用各自匹配的坐标基线。 | `experiments/difftraj/probe_sampling_guidance.py`，`docs/results/difftraj-five-motion/validation-summary.json`，`docs/results/general-speed-class/{base,speed}-{42,43}.json`，`docs/results/velocity-class-control/*-config.json` |
| 第 4 页，表示与车型 | 验证集 OD JS 为坐标 0.2357 / 0.2448，速度 0.3398 / 0.3470。统一前导零。给出 53 对匹配模拟行程的分母、固定条件换标签的对照以及低速时间差恢复比例。 | `docs/results/velocity-class-control/{coordinate,velocity}-{42,43}.json`、`balance.json` |
| 第 5 页，终点与几何条件 | 将箭头串改为种子内并列列。增加单行程 W1 和路线配对诊断，写明沿弧长取点和速度缩放公式。 | `docs/results/velocity-endpoint/{velocity-42,velocity-43,geometry}.json`，`docs/results/velocity-retiming/metrics.json`，`docs/results/route-conditioned-clock/{metrics-42,metrics-43,training-pairing}.json`，`experiments/difftraj/retime_difftraj_paths.py` |
| 第 6 页，冻结测试 | 从同种子坐标基线算相对速度 W1 降幅。117 对匹配行程的低速时间和进入次数各有独立分母。区分逐趟坐标端点完全一致与约 72% 的请求格命中率。 | `docs/results/locked-test/{lock,metrics-42,metrics-43}.json`，`experiments/difftraj/frozen_clock_test.py` |
| 第 7–9 页，讨论、结论及图 | 分别解释速度监督、采样引导、积分漂移、几何条件与弧长重定时。说明运动、空间质量和车型响应各用什么证据；图 1–5 和车辆地图均在正文引用。 | `docs/results/velocity-class-control/direction-debug.json`，`docs/results/route-conditioned-clock/common-routes-42/metrics-43.json`，冻结测试两份指标与配图 |
| 第 10–15 页，附录 | 补入公交末端微调的时间对齐、排序与持续低速损失和位置锚定项。保留每类两趟速度着色地图。 | `experiments/difftraj/terminal_bus_train.py`，`docs/results/terminal-bus/{A,pointwise,distribution}-{42,43}.json`、`metric-audit.json`，`deliverables/speed-progress/maps/` |

网络版本固定在 [DiffTraj 网络代码](https://github.com/Yasoz/DiffTraj/blob/27d25a9eb4cb94bcbe76068d5c8825f713a7ac2c/utils/Traj_UNet.py) 与 [上游配置](https://github.com/Yasoz/DiffTraj/blob/27d25a9eb4cb94bcbe76068d5c8825f713a7ac2c/utils/config.py)。

八张数值表按其展示精度逐项对照 JSON。公交附录中种子 42 的分布损失低速时间误差按原始精度直接取两位为 −12.09 pp。正文保留两种子各自的结果。关于弯道配对与长度误差的解释对应可计算的几何机制；现有实验没有单独估计每种机制的贡献。路网连通性、跨路网迁移和真实公交停站位置均无本冻结测试的评价数值，已列作研究边界。
