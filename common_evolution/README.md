# 许多量子态一起演化，能重建什么？

先看 [6 页研究报告](report.pdf)，推导、实验条件与限制见 [技术说明](METHODS_zh.md)。[原提案](prior/same-state/proposal.pdf)及早期静态模流复核均在 prior 内。该目录独立于 LoopReasoning。

## 计算结果

- [自旋重建](results/spin.json) 和 [逐条件成功数](results/graph_scores.csv) 记录 16、25、30 自旋共 9,344 套系统。每个系统都提供一个新乘积态和一个新 Haar 随机纯态用于评分。四组高重复输入和打乱输入顺序是负对照。[额外局部场](results/fields.json)使用原来的系统和新的读数，另测一个 Haar 随机纯态。
- [同一基态两种规律](results/pockets.json) 和 [所有态共用同一对规律](results/common_pair.json) 复用了同一批 1,048,576 个不同的占据态。覆盖比值是远程除以短程。前者的比值分位顺序为最小、1%、5%、25%、50%、75%、95%、99%、最大，后者为最小、5%、50%、95%、最大。频率比采用后面这五个分位。
- [弱通道](results/weak.json) 各规模的行按乙占比 0、1/128、1/64、1/32、1/16、1/8、1/4、1 排列，各列为 50%、75%、90% 覆盖，−1 表示在 1 至 512 内没有达到标准。
- [有限测量预算](results/pulse.json) 各窗口依次为 (0.005, 0.01, 0.02)、(0.25, 0.5, 1)、(1, 2, 4)。预算按一万、十万、一百万排序。连续测试的 within 按 5%、10%、20% 相对误差给出成功个数，分母均为 2,048。候选对初测为每个假说各两万轮。[复查](results/pair_repeat.json) 每个假说各一百万轮。[波包](results/packets.json) 记录了两类粒子在同一探测点达到峰值的时间。
- [设备记录](results/hardware.json) 按 5 秒采样整理。首次自旋批次完成后扩大了 25 与 30 自旋样本，两段日志合在一起才是完整记录。重新运行全部自旋时只有一段日志。设备记录的区间包含进程启动及同步时间。所有 GPU 批次均已结束。
- [绘图目录](figures/) 每幅图有 PDF、PNG、英文说明和 LaTeX 代码。将 figures 整个目录放到论文根目录，加载 graphicx 后使用相应的 tex 文件。

## 如何复现

运行环境为 Python 3.10.16、NumPy 1.23.5、PyTorch 2.6.0+cu126、Matplotlib 3.10.9、CUDA 编译器 12.8。八张 NVIDIA L20X，计算能力 9.0，驱动 570.148.08。本次 30 自旋主实验的显存实际采样峰值为每卡约 82 GiB，推荐每卡至少留出 96 GiB。CUDA 核由 build.sh 从 kicks.cu 构建。单独查看报告和汇总无需 GPU。

解压后在本目录执行以下命令。新目录保留与存档计算的隔离。若在已有结果的目录内运行，部分脚本会跳过已计算的分片并重写日志。

~~~bash
target=$(mktemp -d)
cp -r prior *.py *.sh *.cu "$target/"
cd "$target"
bash reproduce.sh
~~~

只复核已有数据时，先进入包含 results 的目录。下列命令不重新生成量子态。汇总自由费米子网格的脚本会导入 PyTorch。

~~~bash
python summarize_pockets.py
python summarize_pair.py
python summarize_weak.py
python summarize_spin.py
python summarize_fields.py
python figures.py
~~~

报告为手写排版稿，按本次输出填写。重新排版时使用 Python typst 0.15.2、DejaVu Sans 和 Noto Sans CJK SC，运行 python typeset.py 字体目录路径。运行结果与报告数值是否一致可逐项比照 JSON 和 CSV。换用不同 GPU、数学库或随机数实现时可能有浮点或抽样差异。

## 原始分片

所有 NPZ 均可用 numpy.load 打开，不需要反序列化 Python 对象。

- pockets 下有 256 片，每片 4,096 个初态。ids 是网格行优先编号，low、high 为端点，W8、WL 按 50%、75%、90% 排列。norm_error 记录总缺失量偏差，mismatch 包括占据错误和零能点。
- common_pair 的两位数字文件给出固定能带的 A、B。check 文件给出子网格和例外样本。values 每五列一组，依次为三项覆盖、归一化误差、符号错误数，先短程后远程。
- weak 的 L 开头文件按乙占比、时间、覆盖标准排列。其余文件按设备交错分时刻。
- spin 的文件名含自旋数、设备号和分片号。label 为 0 表示环，为 1 表示周期网格。J 为真实矩阵，estimates 为各条件估计矩阵。scores 依次按系统、shots、M、指标排列，末维为边 F1、整图正确、耦合矩阵相对 Frobenius 误差。controls 按系统、cases、指标排列。forecasts 依次按系统、新态种类（乘积、Haar）、cases、指标排列，末维为保真度、单点 Z 的均方根误差、归一化偏差。cases 中的数字表示输入组数，low_shots 表示 64 组各测千次。
- fields 的 metrics 按系统、处理方法（忽略、估计磁场）、指标排序，末维为边 F1、整图正确、耦合相对误差、Haar 保真度、归一化偏差。h 和 h1 分别是真值与估计值。
- pulse.npz 的 grid、test、W、probs、chosen 给出校准比例、测试比例、覆盖点数、局部读数概率和选择的校准索引。W 和 probs 先放校准再放测试。实际计数可用脚本中的种子重放。

完整包内的 SHA256SUMS 覆盖全部分发文件及原始分片。可在解压后的目录运行 sha256sum -c SHA256SUMS 校验。
