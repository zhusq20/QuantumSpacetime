# 内部观察者会选择同一套时空吗

先看[六页中文报告](report.pdf)。[方法与推导](METHODS_zh.md)说明何时两套解释严格不可区分，何时引入了不同的物理接入方式，如何实现记忆、发信、因果干预与无偏选择。

## 查看结果

- [记忆长度、通信和选择](results/memory.csv) 按所有系统、上一轮 160 套和新增 1,024 套分别汇总。数值为概率，乘 100 后为百分比。match 为个人判断符合本地开关，agree 为三人给出同样答案，all_correct 为三人各自选对。fraction_random_risk 为模型选错导致的额外预测平方误差与随机二选一的比值。
- [127 条记录的逐系统结果](results/by_system_127.csv) 与[按系统成对重采样的变化区间](results/changes_127.csv)。shared 为共用开关，independent 为三个独立开关，split 为至少存在一个不同。三者互有关联，不相加当作系统总数。
- [识别分歧](results/recognition.csv) 和[所有计数交换结果](results/compatible.csv)。[三开关相干演化](results/switches.csv) 的初始读数为 0，内部相位每步增加 π/64。
- [环形网络](results/network_summary.csv)、[逐个刻度](results/network_ticks.csv) 与[记录和保持](results/retention.csv)。邻居与最远配对分别为 near 和 far。每个环的初始权重相同。保持实验在每种网络中都从指定的同一记录重新开始。
- [世界与装置](results/survey.csv)、[两钟事件匹配](results/timing.csv)、[数值检验](results/summary.json) 和[硬件记录](results/hardware.json)。GPU 是共享资源，日志中整卡利用率包含其他任务。工作进程最后两项为累计秒数和本进程分配器峰值 MiB。
- [四张图](figures/) 各有矢量 PDF、PNG、英文 Markdown 图注与 LaTeX 排版片段。论文根目录需含 figures，且导入 graphicx。

### 通信方案的字段

| mode | 规则 |
|---|---|
| solo | 独立作答 |
| ring | 每人把独立选择发给下一人，收信者按共用假设更新一次 |
| q10、q25、q50 | 已知的消息翻转率分别为 10%、25%、50% |
| wirecut | 消息被替换为无关的公平位，收信者不知情 |
| erase | 配对证据丢失，仍交流一轮 |
| first、first_ring | 只用第一种背景，分别独立与交流 |

## 复核

解压后在 inside_observers 目录中操作。两包都附逐系统汇总与代码。完整包另含计数收缩后的全部条件概率、逐刻网络数据、十套完整矩阵样例及验证文件。请先检查原包，再在副本中运行会更新结果的脚本。

~~~bash
sha256sum -c SHA256SUMS
~~~

完整包在 CPU 上只用 NumPy 即可完成以下复核。verify.py 直接以独立矩阵计算核对十套模型、全部八种接入组合和四个小环。analysis.py 从结果数组生成汇总，并按系统做成对重采样。

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python verify.py
python analysis.py
~~~

使用 Matplotlib 3.10.9 和 python render.py 可从两个包的 CSV 重绘全部图。在安装 typst 0.15.2 的 Python 包及 DejaVu Sans 后，以 python typeset.py /path/to/fonts 编译报告，字体目录需含 Noto Sans CJK SC 常规和粗体。

## 从头运行八卡实验

使用 Python 3.10.16、PyTorch 2.6.0+cu126、CUDA nvcc 12.8、NumPy 1.23.5、SciPy 1.15.2 与 8 张 NVIDIA L20X。构建目标 sm_90。每个进程的 PyTorch 分配器设置 3 GiB 上限。上游生成器、随机种子和上一轮 160 套索引已放在 upstream 内，无需其他项目文件。新运行建议复制源码到空目录，避免覆盖归档。

~~~bash
mkdir ../observer_rerun && cp -r *.py *.sh *.cu *.typ upstream ../observer_rerun/
cd ../observer_rerun
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash build.sh
for name in survey council reversible timing compatible network retention
do
    bash run8.sh "$name" || exit 1
done
python hardware.py
python verify.py
python analysis.py
python render.py
~~~

- worlds.py 与 sensor.py 生成两套局部模型和嵌入的量子装置。survey.py 记录初态、脉冲和新设置的响应概率。编号 new 开头的是新增种子。
- council.py 在每套系统内精确求和，输出数组按系统、记录数、开关串、最终投票串排列。位序从低位开始，1 表示 A，0 表示 B。前两维分别是每卡 148 套与 11 个长度。reversible.py 用 21 个逻辑量子位的纯态向量核查每人 3 条记录的情况。
- timing.py 验证两只钟之间的事件子空间关系。compatible.py 与 compatible.cu 枚举每人发送完整计数后的所有组合。
- network.py 与 network.cu 演化所有开关位，retention.py 改用已记录的同向初态。网络每行六个统计量依次为范数平方、相邻一致概率、最远配对一致概率、选择 A 的平均概率、全 B、全 A。ids 中 −1 表示等强环，排除在随机网络平均之外。
- 数值结果为模型中记录的 Born 概率。少量浮点误差会随并行归约次序变化。不同软硬件可能改变随机矩阵的抽样轨迹，已保存的矩阵与测量记录可以在 CPU 上独立复核。
