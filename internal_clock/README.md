# 内部钟与共同演化

先读 [5 页报告](report.pdf)。[物理定义与推导](METHODS_zh.md)说明两种模型的区别、观测限制和参数。上一轮结果未被覆盖。本目录的模拟和制图代码自成一套。

## 快速复核

- [离散钟统计](results/history.json)、[成功数 CSV](results/history.csv)、[不规则网络独立复测](results/replication.json)、[周期钟统计](results/rotor.json)。
- [数值交叉核对](results/verification.json)、[八卡采样摘要](results/hardware.json)。各阶段的设备记录可能重叠，不能直接将时长相加。最初的批次记为 first-generate，随后增大样本并续算，均已完成。
- [图表目录](figures/)含 PDF、PNG、英文说明及 LaTeX 排版片段。将 figures 放在 LaTeX 项目根目录并加载 graphicx。
- 完整包、轻量包各自有 SHA256SUMS，在解压目录运行 sha256sum -c SHA256SUMS 核对。

完整包中的 observations 只含离散钟主条件的匿名正结果计数，按系统、钟面编号、制备、物质位置、XYZ 方向排列。每项总数 10,000。只用 NumPy、SciPy 和两个脚本即可重新完成直接排序与图推断。

~~~bash
OPENBLAS_NUM_THREADS=1 python blind_only.py
~~~

脚本只读 observations，输出到 predictions。随后执行 python compare.py 才打开原运行的估计做比较。完整包保留本次运行各实验的逐系统结果。轻量包内含报告、方法、汇总、绘图与计算源码，若要运行盲测需先重新生成数据。

## 八卡从头运行

本次使用 Python 3.10.16、NumPy 1.23.5、SciPy 1.15.2、PyTorch 2.6.0+cu126、Matplotlib 3.10.9、CUDA 编译器 12.8、8 张 NVIDIA L20X。CUDA 编译目标为 sm_90。按顺序运行时建议每卡至少 90 GiB 空闲显存。程序需要能够看到编号 0 至 7 的八张卡。运行以下命令建立隔离副本，避免旧分片或日志影响结果。

~~~bash
target=$(mktemp -d)
cp *.py *.cu *.sh "$target/"
cd "$target"
bash reproduce.sh
~~~

显式历史态、振幅与条件均值使用双精度。原始条件均值缓存可由 generate.py 重建，未放入压缩包。GPU 并行求和的最后几位和随机库的实现可能引起微小差异。报告按本次结果撰写。重排版使用 Python typst 0.15.2、DejaVu Sans 与 Noto Sans CJK SC，在包含 report.typ 和 figures 的目录执行 python typeset.py 字体目录。

## 逐系统数据

- results/sealed 记录离散钟真实参数和编号，results/blind 保存估计。route 是时间序号到匿名位置的映射，perm 是匿名位置到真实序号的映射。scores 第一维顺序见 names，末维为全序正确、相邻正确率、两两正确率、整图正确、边 F1、耦合相对误差、旋转角绝对误差和磁场均方根误差。
- results/replay 保存重匹配、匹配成本与新态保真度。F 的行是真实序号，列是预测序号，aligned 的两行分别为直接排序和重匹配后的逐刻度评分。results/replication 为独立复测。
- results/rotor 记录周期钟参数、真实钟面位置、推断角度及各条件评分。score1000 等数组末维为图正确、带符号强度正确、边 F1、校准和测试相位均方根误差、平均和最大短弧间隔绝对误差、全局方向。单位为弧度。K4、K8、K12 仅改变校准位置数，每项测量次数固定。even_true 和 even_folded 比较真实钟与折叠相位。lifted 为已知加倍时的参照对照。
- results/haar 保存随机纯态的能量权重和 8 个新位置的预测评分。results/winding 是不知道是否加倍的独立测试，mult 为真实倍数，w 为带符号估计，diff 为角误差。
- 汇总中五个分位依次为最小、5%、50%、95%、最大。所有数据均为模拟。所有预设的模型条件和阈值见方法文档。
