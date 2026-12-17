# 从未划分的量子态重建子系统与相对时间

先读[五页报告](report.pdf)。[物理推导与方法](METHODS_zh.md)给出完全等价的构造、两种盲测的输入假设、秩检验和局域性度量。所有输出来自本目录的独立数值研究。没有改动前几轮文件。

## 结果与检查

在解压后的 free_factor 目录内运行下列命令。先核对原文件，再在副本上运行会改写输出的脚本。collect.py 只需 NumPy，会校验系统数、反例的一致性和盲测结果。

~~~bash
sha256sum -c SHA256SUMS
python collect.py
~~~

- [纯历史态与单份参照的等价模型](results/twins.csv) 用 ref 区分是否还保持一份混合态。两个条件各有 512 组。purity 是钟和物质之间换基矩阵的算符纯度，等于 1 才能分成两个独立换基。
- [改变数量、维数和钟的长度](results/dimensions.csv) 同一 seed 的两行共用原始六刻模型。T 是替代解释的刻度数。max_column 检查完整可制备子空间的所有基向量。
- [两份辅助态盲测](results/main.csv) 和 [四份打乱的辅助态盲测](results/contest.csv) 各 512 套。ok 同时考核位置、成员、投影顺序、边及全部新态预测。rev 为 1 表示推断方向与生成器相反。数值上极接近 1 的得分会因双精度误差略超出 1。
- [可预测但划分不同](results/competing.csv) 的 matter 与 local 各有 160 套，对应只重划物质以及同时重划钟与物质。a 和 b 代表两套解释。multibody 为三体及以上生成元项的归一化平方范数。对一般随机物质划分没有预设两体真图，请忽略该条件的 b_graph 列。
- [扰动与拒绝](results/robust.csv) 和 [最小残差强制选择](results/relaxed.csv) 在相同种子下比较，均复用第一组的 160 套。mixed 为辅助态的混合比例，history 为训练向量中的正交振幅。空白表示算法提前拒绝。
- [汇总](results/summary.json) 中四元列表按最小、中位、均值、最大排列。[硬件](results/hardware.json) 与 [日志](results/logs/) 保留八卡分工。每个工作进程记录的最后两列为从本阶段循环起点起算的秒数和 PyTorch 分配峰值 MiB。设备记录含其他进程，不能当成本项目的利用率。
- [三张图](figures/) 各有 PDF、PNG、英文说明及 LaTeX 片段。在论文根目录下放置 figures 目录，加载 graphicx。

## 可在 CPU 上重新进行盲测

完整包附两份辅助态的 20 套匿名样例，覆盖全部尺寸，另有四份辅助态的 5 套竞争样例。其余实例保留生成种子和逐系统指标。轻量包包含脚本、图、所有逐系统 CSV、日志和报告，不含大型矩阵。以下操作仅用于含样例的完整包。decode 步骤完全不打开真值和原始预测，独立写入 results/replayed。score 才读取答案。

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python replay.py decode
python replay.py score
~~~

第一组样例分别保存在 results/anonymous、results/sealed 和 results/predicted。竞争组在 results/contest_examples，input 是匿名数据，truth 是评分数据，output 是原预测。匿名历史矩阵每列是一种制备，不含时刻、局部测量编号、维数列表或哈密顿量。单个系统只有一个共同的实验室坐标。各个样例的文件名供生成和评分配对，推断函数只接收数组。判断刻度允许整体反转，CPU 与 GPU 给出相反方向仍然可以通过。

## 从头生成

本次环境为 Linux、Python 3.10.16、NumPy 1.23.5、SciPy 1.15.2、PyTorch 2.6.0+cu126、Matplotlib 3.10.9 和 8 张共享的 NVIDIA L20X。每个进程的 PyTorch 分配器限制在 3 GiB 以内。最大矩阵维数 2304。不同机器的浮点结果、特征向量相位和方向可能有差别。

以下在新的空白目录执行，避免覆盖随包提供的观测。

~~~bash
mkdir ../free_factor_rerun && cp *.py *.sh *.typ ../free_factor_rerun/
cd ../free_factor_rerun
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for phase in twins dimensions study contest competing robustness relaxed
do
    bash run8.sh "$phase" || exit 1
done
python collect.py
python hardware.py
python render.py
python replay.py decode
python replay.py score
~~~

报告已编译。要重新编译，安装 typst 0.15.2 的 Python 包，准备 Noto Sans CJK SC 常规与粗体及 DejaVu Sans，运行 python typeset.py /path/to/fonts。

## 代码分工

- prepare.py 和 plans.py 仅定义生成器和任务清单。guard.py 限制共享卡显存。twins.py 与 dimensions.py 独立构造等价历史映射。
- discover.py 和 dense.py 分别从两种制备关系提出候选分解。ops.py 做约化运算。infer.py 只接触传入数据，完成钟、顺序和作用图推断。judge.py 在估计结束后打开标签对齐及评分。
- study.py 运行两份辅助态条件。contest.py 在四个混合态中枚举六个配对。competing.py 生成两类同时可预测的竞争分解。robustness.py 和 relaxed.py 共用扰动种子。
