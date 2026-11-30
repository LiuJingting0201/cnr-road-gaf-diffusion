# Speed_Progress_5 定稿校样

核对第 1 页格心的第二坐标原点及训练均值（a_y，2329.835 m），第 3 页累计信号权重使用 overline，第 4 页引导公式下无独立引号；第 5 页验证集低速时间差经 balance.json 确认为 +26.08 / +25.09 pp。第 6、7 页每列分别标明种子与方法，逐行对照路况条件消融与冻结测试 JSON。第 12 页显式标出 42 / 43 的顺序。润色两阶段解码、公交速度打乱诊断与结论的后续评价。同步标准文件名、定稿 PDF 和 Overleaf 工程。

# 正文逐段修订

按审阅意见重写 Porto 至 MoST 的研究动机，分开说明数据、请求、空间格、标准化、两阶段生成及评价。前向扩散和噪声损失统一使用 ε。串联六项实验的比较理由，精简讨论、结论及公交末端微调说明。验证集独立速度模型在 53 对中的种子 42 低速时间差为 +26.08 pp；冻结测试组合模型在 117 对中为 +24.62 pp，分别对照 `velocity-class-control/balance.json` 和 `locked-test/metrics-42.json`。八张定量表核验，图 2–5 图注按所示种子标注。

# 最终校样核验

以 `193c3b1` 后的当前 17 页工程 `ae4a8a4` 为底稿。工作区未找到单独命名的 `Speed_Progress_3.pdf`。

- 第 3 页对照 `experiments/difftraj/five_class_train.py::speed_supervision`，固定权重是 0.05。为公式引入系数符号并单列其取值，补全 Gaussian noise 的 epsilon 字母和文字释义。
- 第 4 页保留两个独立的种子列。第 5、6、12 页成对数据统一使用不可拆分的数值对，显式排印斜杠与带符号数值；第 6 页补明种子次序 42 / 43。
- 公交附录据 `docs/results/terminal-bus/{A,pointwise,distribution}-{42,43}.json` 复核。种子 43 基线与时间对齐模型的低速时间误差分别为 −13.62、−12.78 pp，分布损失模型的速度 W1 为 0.7209 / 0.7654 m/s。
- 删除图 2–5 图注末尾指向另一种子图片的标签。各图图注只标识当前图。八张定量表逐行对回 JSON，并从新 PDF 提取文字确认负号、分隔符和 epsilon 可读。检查全部 17 页的渲染及交叉引用。

# 第二轮修改与核验清单

依据仓库提交 `193c3b1` 的完整 LaTeX 工程修订。当前工作区没有单独名为 `Speed_Progress_2.pdf` 的文件。上一版中对应的扩散公式和公交表格在新版分别位于第 3、12 页。

| 新版位置 | 修改 | 核验记录 |
|---|---|---|
| 第 1 页 | 从 Porto 单类出租车的条件生成与四项空间分布评价，过渡到 MoST 的多车型运动实验。区分 Porto 的 15 秒采样间隔和 SUMO 的 1 秒。 | `deliverables/porto-120-report/report.tex`、`experiments/difftraj/verify_five_40k.py` |
| 第 1 页 | 给出训练坐标最小/最大值、每轴格宽、边界裁剪、二维索引与起点格心。列明坐标、起点偏移、速度的训练统计及正反变换，请求连续字段逐列标准化。在 1 秒采样下，平均步长与平均速度数值相同。 | `experiments/difftraj/expand_five_40k.py`、`velocity_difftraj.py`、`pooled_velocity_fit.py`。远端只读检查 `/workspace/cnr-experiments/pooled-velocity-class-v1/prepared/normalization.npz`，SHA-256 为 `3f119457aa5aef14c1fa60e147d0070424b1a5b1bcd56e2bd8bbe7872fac1eaf`，与 `docs/results/velocity-class-control/velocity-manifest.json` 一致；准备清单哈希与 `docs/results/locked-test/lock.json` 一致。 |
| 第 2–3 页 | 分步解释如何用同一请求、类别和噪声得到道路形状候选和速度序列，并按弧长输出带时间的坐标。前向公式分别标出干净信号、注入噪声、通道、时间 token 和噪声层级。 | `experiments/difftraj/frozen_clock_test.py`、`retime_difftraj_paths.py`、`five_class_train.py` |
| 第 3–6 页 | 解释局部速度监督、累积终点误差及以格宽度量误差的原因。0.05、0.1 是实际对照使用的固定系数。说明依据各自匹配基线作出的取舍。 | `docs/results/difftraj-five-motion/PROTOCOL.md`、`docs/results/velocity-endpoint/config-42.json`、`config-43.json`、`RESULTS.md` |
| 第 5 页 | 验证集的有符号对照逐项给出分子分母。公交减自行车的低速占比差恢复 65.8% / 63.3%，乘用车减摩托车的平均绝对加速度差恢复 74.9% / 79.7%。两组结果采用不同匹配样本和运动指标。 | `docs/results/velocity-class-control/balance.json`，分别取 `bus_minus_bicycle` 和 `passenger_minus_motorcycle` 的 observed/generated mean |
| 第 8 页 | 讨论区分实测变化与机制解释；结论分别归纳冻结集收益、条件和路网边界、下一步可检验的问题。 | `docs/results/{general-speed-class,route-conditioned-clock,locked-test}/` 的配对结果与协议 |
| 第 5、7、9–11、13–17 页 | 图 1–10 使用 LaTeX 自动编号和交叉引用，图与图注绑定。车型干预和路线几何消融独立成页。五类车辆地图各自有编号、请求选择和读图说明。 | 主文 5 张图及 10 张单请求地图。逐页渲染检查，独立编译 Overleaf 工程。 |
| 第 12 页 | 公交试验说明如何控制末端微调的可训练范围，怎样对比点对点与分布损失，给出两遍数据与 128 次更新的关系。种子 43 基线生成低速占比 20.374874%，SUMO 为 33.991457%，相减为 −13.616583 pp，显示为 −13.62 pp。 | `experiments/difftraj/terminal_bus_train.py` 与 `docs/results/terminal-bus/A-43.json`。八张定量表再次按各行显示精度核对 JSON。 |

## 第一轮记录（以下页码指上一版）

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
