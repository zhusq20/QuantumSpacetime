# 哪些自由度在计时

[五页中文报告](report.pdf) 和 [模型、可识别性推导与局限](METHODS_zh.md) 记录了本轮结果。与前两轮在不同目录下独立保存。完整包保留原始观测、匿名预测、生成参数和各阶段输出，不保存可由这些参数重生的整批态向量。轻量包保留代码、报告、图、日志和逐系统统计。

## 不使用 GPU 的核查

在解压后的 hidden_clock 目录下运行以下命令。checks.py 只依赖 Python 标准库。完整包会从分卡记录重建 spectrum.csv，轻量包直接核查已有文件。

~~~bash
sha256sum -c SHA256SUMS
python checks.py
~~~

- [单钟测量与重建](results/eval.csv) 和 [按规模及钟位数分组](results/eval.json)。一行代表一个系统。clock 为成员集合，time 为完整顺序，graph 为全部边和非边，all 要求同时正确。local 与 pair 表示单点或两两校准，exact 表示理想期望。角度、误差等连续量在汇总文件中按最小值、第 5 百分位、中位数、第 95 百分位、最大值排列。
- [整个时钟的理想约化态方法](results/spectrum.csv)、[秩与独立洗牌对照](results/rank.csv)、[两两校准的新初态预测](results/out_of_sample.csv)。aligned 按推断读数评分，sorted 直接按真实步数比较，shuffle 将对应的真实读数错移一格。
- [双钟与额外制备](results/two_clocks.csv)、[保真度曲线与汇总](results/summary.json)、[八卡运行采样](results/hardware.json)。GPU 每五秒记录一次，包含进程启动，短作业的峰值可能落在两次采样之间。
- [制图目录](figures/) 每张图附 PDF、PNG、英文说明与 LaTeX 排版片段。将 figures 放在论文根目录并加载 graphicx。图中连接来自已推断的矩阵，编号与几何排列仅用于展示。

## 从生成器复现

本次运行使用 Linux、Python 3.10.16、NumPy 1.23.5、SciPy 1.15.2、PyTorch 2.6.0+cu126、CUDA nvcc 12.8、8 张 NVIDIA L20X。需要可用显存超过约 105 GiB 的单卡八张，构建目标 sm_90。种子由脚本固定，不同 GPU 的并行归约次序可能造成末位浮点差异。以下命令在新目录运行，不覆盖原始统计。若已有其他复现目录，请改用新的目录名。

~~~bash
mkdir ../hidden_clock_rerun && cp *.py *.sh *.cu ../hidden_clock_rerun/
cd ../hidden_clock_rerun
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash build.sh
bash run8.sh acquire
bash run8.sh joint
python predict.py
python evaluate.py
bash run8.sh forecast
bash run8.sh double
bash run8.sh perturb
bash run8.sh spectral
bash run8.sh spectral_score
python uniqueness.py
python summary.py
python checks.py
python hardware.py
python render.py
~~~

用 Matplotlib 3.10.9 生成图。报告可在含 report.typ 和 figures 的目录中以 typst 0.15.2 的 Python 包编译，运行 python typeset.py /path/to/fonts，字体为 DejaVu Sans 与 Noto Sans CJK SC 常规和粗体。PDF 已附。

## 数据边界

- source.py 与 anonymous.cu 生成复振幅，engine.py 负责 CUDA 调用。acquire.py 启动时在每张卡用 test.py 对照 14 位独立 NumPy 实现。sealed 文件保留生成器参数。blind 文件保留单点测量和按估计方向得到的条件读数。
- joint.py 用估计位集合模拟两两测量后复测物质，另存整钟约化矩阵。find.py 与 pairfit.py 的输入没有真时序与真图。predict.py 只读取 blind 和 joint 内相应测量数组，不读 sealed。evaluate.py 才进行标签对照。文件中用于复核的精确概率和理想读数不会送入有限采样估计器。
- spectral.py 的 recover 函数只接收匿名约化态。脚本随后调用模拟器按新方向重测。spectral_score.py 负责独立评分。uniqueness.py 只有在事后数值核验和构造负对照时使用真标签。
- alternatives.py 只看匿名复振幅。double.py 和 perturb.py 调用它搜索、拟合并在新态上检验，最后按隐藏标签评分。完整包保留每套的六位约化态、推断参数、搜索计数与逐刻度保真度。
- 仅重算完整包的秩、统计和图时，在解压后的副本中设置上述线程数并执行 uniqueness.py、summary.py、checks.py 和 render.py。脚本会更新同名结果。完整包内的 NumPy 数组不依赖 GPU 即可读取。
