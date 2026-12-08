# Day 03 · KV cache 到底占多少内存

> **Phase** 1 · serving
> **日期** 2026-12-08 · **机器** DGX Spark · [Spark] · **耗时** 约 10 min，环境准备另计

计算 Qwen3.5-9B 的缓存大小，再核对 vLLM 实际分配的张量。三组配置各启动两次，缓存池为 11.07 到 23.28 GiB。按实际布局计算的字节数，与六次张量存储测量全部一致。

你会做这几件事：

- 从模型配置区分全注意力层和线性注意力层
- 分别计算普通 KV、递推状态和对齐后的缓存页
- 改变最大请求长度与内存预算，各保留两次结果
- 核对缓存池字节数、日志 token 容量和并发估算的区别

结束时会得到一张预测与实测对照表，以及生成这张表的脚本。

## 1. 为什么要学这个

day 02 已经找到分配缓存的管理器。现在要回答一个具体问题：请求长度从 2048 增加到 8192，缓存是否也要扩大四倍？答案取决于“缓存”指什么。

对单条请求，全注意力层保存的历史位置增多，K、V 数据量随之增长。线性注意力层保存固定形状的状态，长度增加时更新状态中的数值。引擎还会预先分配一个池，供多条请求共同使用。这三种量遵循不同的计算规则。

启动日志中的 token 容量也需要单独解释。本次首轮的缓存池为 11.199 GiB，日志报告 91 344 token。直接相除约为 128 KiB/token。但从模型结构计算，八层全注意力每个位置只需 32 KiB。两者为何相差约四倍，是本节要核对的另一件事。

下面先数张量中的元素，再计算整页与整池。§3 读取实际布局和底层存储。§4 将公式逐项代入六次启动结果，检查差异来自哪里。

## 2. 背景

### 2.1 普通 KV 保存什么

**键值缓存**（key-value cache，KV cache）保存注意力层已经算出的 K 和 V。K 用于计算当前查询与历史位置的匹配程度。V 提供这些位置参与加权求和的内容。注意力计算见[附录 D](../../appendix/transformer.md)。

设历史长度为 $S$，KV head 数为 $H_{\mathrm{KV}}$。每个 head 的维数为 $d$。一层的 K 和 V 都是形状为 $S\times H_{\mathrm{KV}}\times d$ 的张量。生成下一个 token 时，只计算新位置的 K 和 V，再读取历史位置的缓存。

直观上，缓存保存的是已经完成的中间计算。它省去历史位置的重复前向计算。当前查询与历史 K、V 之间的注意力运算仍要执行。缓存增长不等于每一步的全部工作量都保持不变。

设全注意力层数为 $L_{\mathrm{full}}$。每个缓存元素占 $b$ 字节。有 $B$ 条请求，第 $i$ 条保存 $S_i$ 个位置。先数单层的一份张量，再乘 K、V 两份和层数：

$$
M_{\mathrm{KV}}=2L_{\mathrm{full}}H_{\mathrm{KV}}db\sum_{i=1}^{B}S_i.
$$

系数 2 分别对应 K 和 V。各请求等长时，$\sum_i S_i=BS$。请求不等长时，必须逐条相加。这个式子只数实际历史位置的逻辑数据量，没有计入权重、工作区、填充和空闲页。

**分组查询注意力**（grouped-query attention，GQA）允许多个查询 head 共用 K 和 V。查询头决定当前怎样读取历史，KV 头决定历史存多少份。计算存储时应使用 KV head 数，不能使用查询 head 数。

### 2.2 这个模型只有八层普通 KV

全注意力（full attention）为每个历史位置保存 K 和 V。模型配置列出了各层类型。Qwen3.5-9B 的文本部分有 32 层，其中全注意力层为 8 层。其余 24 层使用线性注意力（linear attention）。[^qwen-config]

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../site_src/assets/fig-hybrid-cache-dark.svg">
  <img class="fig" alt="Qwen3.5-9B 的两种缓存：8 层全注意力逐 token 保存 K 和 V，24 层线性注意力为每条请求保存固定形状的卷积与递推状态" src="../../site_src/assets/fig-hybrid-cache-light.svg">
</picture>

图中两条路径都会保留历史信息，保留形式不同。全注意力缓存增加一个位置，就多一组 K 和 V。线性注意力更新已有状态，不为每个位置追加同样的张量。两种内存必须分开计算。

全注意力部分有 4 个 KV head，每个 head 的维数为 256。bf16 每个元素占 2 字节。代入上式可得：

$$
\frac{M_{\mathrm{KV}}}{\sum_i S_i}
=2\times8\times4\times256\times2
=32768\ \mathrm{bytes/token}.
$$

因此，全注意力部分每个历史位置需要 32 KiB。这里使用 $1\ \mathrm{KiB}=2^{10}$ 字节，$1\ \mathrm{MiB}=2^{20}$ 字节，$1\ \mathrm{GiB}=2^{30}$ 字节。单位换算固定使用二进制，不与十进制 GB 混用。

对一条保存 2048 个位置的请求，逐项相乘：

$$
M_{\mathrm{KV}}(2048)=2048\times32768
=67108864\ \mathrm{bytes}=64\ \mathrm{MiB}.
$$

保存 8192 个位置时为 256 MiB，正好增加四倍。这是全注意力部分的推导值。32 KiB/token 还没有包含另外 24 层的状态，更没有包含引擎中的空闲缓存空间。

### 2.3 线性注意力保存递推状态

Qwen3.5 的线性注意力使用门控 Delta 网络（Gated DeltaNet）。历史信息累积到递推状态（recurrent state）中。模型卡说明了混合结构，实际状态布局由运行版本决定。[^qwen-card]

“递推”指下一时刻的状态由上一时刻的状态和当前输入更新得到。状态的内容随 token 改变，形状保持不变。因此，生成更多 token 不要求按历史长度保存更多份状态。这里讨论本次运行的缓存模式，不推导 Gated DeltaNet 的更新方程。

本次运行解析出的每层状态有两项：

$$
X_{\mathrm{conv}}:\ (3,8192),\quad \mathrm{bf16},
\qquad
X_{\mathrm{rec}}:\ (32,128,128),\quad \mathrm{fp32}.
$$

第一项是卷积状态，第二项是递推状态。形状的各维相乘得到元素数，再乘该张量的元素字节数。模型权重采用 bf16，不表示所有缓存也采用 bf16。单层有效字节数为：

$$
\begin{aligned}
M_{\mathrm{conv}}&=3\times8192\times2=49152\ \mathrm{bytes},\\
M_{\mathrm{rec}}&=32\times128\times128\times4=2097152\ \mathrm{bytes},\\
M_{\mathrm{state,layer}}&=49152+2097152=2146304\ \mathrm{bytes}.
\end{aligned}
$$

24 层合计 49.125 MiB。这是由实测布局推导的有效数据量，不含页填充。状态形状和 dtype 保存在 §4 的 CSV 中。

本次 `mamba_cache_mode=none`，每条请求为每层保留一个状态页。其他缓存模式的保留规则不同，不能沿用这个数量。vLLM 用 `MambaSpec` 表示这种缓存布局；名称不表示模型采用了 Mamba 的全部结构。[^cache-spec]

两部分相加，可以得到单条请求的逻辑缓存数据量：

$$
M_{\mathrm{logical}}(S)=32768S+24\times2146304.
$$

保存 2048 个位置时，合计 $64+49.125=113.125$ MiB。保存 8192 个位置时，合计 $256+49.125=305.125$ MiB。这些是按形状计算的值，不是两次峰值测量。长度增加四倍时，固定状态项没有增加四倍。

### 2.4 全注意力块为什么包含 528 个 token

缓存页（cache page）是管理器分配和回收的单位。请求需要一个新位置时，管理器按整页提供空间。最后一页未使用的位置也占着存储。vLLM 的混合缓存管理器要求各组使用相同的页字节数。全注意力页与状态页因此需要对齐。[^hybrid]

单个全注意力层，每个 token 的 K 和 V 占：

$$
2\times4\times256\times2=4096\ \mathrm{bytes}.
$$

状态有效字节数相当于 $2146304/4096=524$ 个这样的 token。这给出了容纳状态所需的字节数。实际启动选择了 528 个 token 的注意力块；这个块长来自本次运行的布局记录，不能仅凭除法确定。对应页大小为：

$$
P=528\times4096=2162688\ \mathrm{bytes}.
$$

状态页填充到同样的大小，每层多出 $2162688-2146304=16384$ 字节。因此，状态有效数据是 49.125 MiB，24 个状态页则是 49.5 MiB。页中填充的字节不保存额外历史信息。

全注意力也会产生未用满的尾页。例如，2048 个位置需要 $\lceil2048/528\rceil=4$ 页。四页可保存 2112 个位置，末页留下 64 个位置的空间。八层合计占 $8\times4P=66$ MiB，高于逻辑 KV 的 64 MiB。

本次布局有四组，每组八层：三组状态缓存，一组全注意力缓存。管理器建立八个共享存储池。每个池供各组中的一层使用，各组通过不同块位置分配空间。[^cache-layout]

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../site_src/assets/fig-cache-pool-dark.svg">
  <img class="fig" alt="设备内存先扣除模型和运行开销，再分配缓存池；四个缓存组共享八个存储池，统一页为 2162688 字节，对应全注意力的 528 个 token" src="../../site_src/assets/fig-cache-pool-light.svg">
</picture>

设 `num_blocks` 为 $N_b$，每组最大层数为 $m$。各组页大小相同时，缓存池分配量为：

$$
M_{\mathrm{pool}}=mN_bP.
$$

本次 $m=8$。直观上，选中一个块位置，就在八个池中各占一页，供该组的八层使用。四组竞争可用块位置，没有各自独占 $N_b$ 块。因此，求总池大小时不能再乘组数 4。

首轮记录 $N_b=695$，代入得到：

$$
M_{\mathrm{pool}}=8\times695\times2162688
=12024545280\ \mathrm{bytes}\approx11.199\ \mathrm{GiB}.
$$

这个池同时包含已分给请求和暂未使用的空间。即使一条请求只需约百 MiB 的页，整个池也可以预先占用十余 GiB。

### 2.5 日志容量和逐请求占用的区别

这个版本报告的 token 容量为：[^capacity]

$$
T_{\mathrm{report}}
=\left\lfloor\frac{N_b}{G}\right\rfloor B_{\min}.
$$

$G$ 是缓存组数，$B_{\min}$ 是各组最小块长。本次分别为 4 和 528。首轮代入得到 $\lfloor695/4\rfloor\times528=91344$ token。该日志按缓存组折算容量，不能把它理解为普通 K、V 张量中的总位置数。

并发估算使用另一种计数。长度上限为 $S$ 时，全注意力组需要 $\lceil S/528\rceil$ 页。三个状态组各需要一页。因此，完整长度请求的缓存上界为：

$$
M_{\mathrm{request}}^{\mathrm{bound}}
=8P\left(\left\lceil\frac{S}{528}\right\rceil+3\right).
$$

缓存容量意义的并发估算为：

$$
C_{\mathrm{memory}}
=\frac{N_b}{\lceil S/528\rceil+3}.
$$

对首轮 $S=2048$ 的配置，一条请求需要 $4+3=7$ 个块位置。页占用上界为 $8P\times7=115.5$ MiB。池可容纳的请求数比值为 $695/7\approx99.29$，与日志一致。小数表示容量比值，实际请求数只能是整数。

将长度上限改成 8192，单条请求需要 $16+3=19$ 个块位置。页占用上界为 313.5 MiB。这里的 113.125、115.5 MiB 和 11.199 GiB 分别指逻辑数据、单请求页占用和整池，不能互换。

$C_{\mathrm{memory}}$ 不是服务实际执行的并发数。调度器还受 `max_num_seqs` 限制，本节固定为 64。也不能用 $T_{\mathrm{report}}/S$ 替代上式。[^capacity] 后者没有按“一组随长度增长、三组只保留状态”的方式计数。

这里还有一个容易误判的数值巧合。用缓存池除以报告 token 容量，约为 128 KiB/token。把全部 32 层代入普通 KV 公式，也会得到 128 KiB/token。两者接近，来自分组与页布局。它不能证明 24 层线性注意力都保存了普通 KV。

### 2.6 两个启动参数控制什么

`max_model_len` 限制一条请求的提示与输出总长度。`gpu_memory_utilization` 决定引擎使用的设备总内存预算比例。它使用设备总量作为基数。

设设备总内存为 $M_{\mathrm{total}}$，预算比例为 $u$。引擎先从 $uM_{\mathrm{total}}$ 中扣除模型加载与运行开销，再确定缓存预算。[^budget] 缓存块数由可用预算和页布局决定。[^cache-layout]

本次设备总量记录为 130 661 007 360 字节。比例从 0.25 改成 0.35，预算增加量可直接计算：

$$
(0.35-0.25)M_{\mathrm{total}}
=13066100736\ \mathrm{bytes}\approx12.169\ \mathrm{GiB}.
$$

这是预算差，不是缓存池必须增长的精确值。启动探测的其他开销也会变化。§4 比较实际池大小，检查增加的预算有多少体现为缓存页。

DGX Spark 的 CPU 与 GPU 共享内存。剩余系统内存也要供其他进程使用。预算比例不能当成进程启动时空闲内存的比例。

固定 $u$ 时，增大请求长度不等于按比例增大整个缓存池。较长请求需要从池中取得更多页，可同时容纳的完整长度请求数随之变化。最大长度还会影响启动探测，仍须查看实际块数。本节的三组配置分别改变长度和预算，用于区分这两种作用。

## 3. 动手

### 3.0 前置

本节从完整模型目录和已准备好的 NGC 镜像开始。镜像通过镜像站取得。模型为 `Qwen/Qwen3.5-9B`，固定 revision 为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。不加载 adapter，不处理图像或视频。本次模型与镜像的[校验指纹](results/provenance.csv)单独保留。

运行环境为 DGX Spark，NGC `26.03-py3`。实际 vLLM 版本为 `0.17.1+a03ca76a.nv26.03.46967107`，PyTorch 为 `2.11.0a0+a6c236b9fd.nv26.03.46836102`。该容器的基础发布说明见官方文档。[^ngc]

以下命令从仓库根目录执行。先填写完整模型目录，再检查镜像与 GPU 任务。

```bash
cd ~/path/to/tokens-to-torque
export MODEL_DIR="$HOME/path/to/Qwen3.5-9B"
export RUN_ROOT="$PWD/private/week1"
docker image inspect nvcr.m.daocloud.io/nvidia/vllm:26.03-py3 --format '{{.Id}}'
nvidia-smi --query-compute-apps=pid,process_name --format=csv
```

镜像须已存在。GPU 任务列表应只有表头。脚本还会在每次启动前重复检查，有计算进程时直接退出。

### 3.1 跑三组配置

实验固定 bf16、`max_num_seqs=64`、`max_num_batched_tokens=2048` 和 seed 42。关闭前缀缓存（prefix caching），并用 eager 模式关闭引擎层的 torch.compile 和 CUDA graph。这样得到的是这组明确配置的内存结果，不代表排除了算子首次调用的开销。

启动脚本先按[完整文件清单](code/artifacts.json)校验模型文件与镜像 ID。已有同名运行目录时直接退出。复跑须使用新的 `RUN_ROOT`，避免混合新旧日志。

运行三组配置，每组重复两次。

```bash
bash days/day03_kv-cache/code/run.sh
```

配置依次为 `2048 / 0.25`、`8192 / 0.25`、`8192 / 0.35`。每组启动独立容器，正常结束后自动删除。超时或中断时，脚本向本次拥有的容器发送 TERM，并等待其停止。命令、启动日志、起止时间和测量 JSON 均保存在 `$RUN_ROOT` 中。

### 3.2 核对张量存储

[测量脚本](code/cache_probe.py) 通过工作进程扩展（worker extension）读取缓存配置与张量。它按底层存储地址去重，再求存储字节数。多个张量视图可以指向同一块存储，不能逐个相加。

脚本先记录缓存池，再生成 16 个 token，最后重新记录。这里检查的是预分配池是否变化，没有测量完整长度请求的峰值。

[汇总脚本](code/summarize.py) 从 head 数、维数和 dtype 重新计算页字节数，再乘以块数与组宽。误差定义为：

$$
e=100\frac{|M_{\mathrm{pred}}-M_{\mathrm{measured}}|}{M_{\mathrm{measured}}}\%.
$$

导出清理后的 CSV。

```bash
python3 days/day03_kv-cache/code/summarize.py \
  --run-root "$RUN_ROOT" \
  --output days/day03_kv-cache/results/results.csv
```

输出包含六行测量。原始日志仍留在私有目录，CSV 只保留配置和数值。

### 3.3 画预测与实测对照图

从清理后的 CSV 生成缓存池对照图，无需启动模型。

```bash
python scripts/plot_week1.py --day 03
```

输出为 `site_src/assets/fig-cache-measured-{light,dark}.svg`。每次启动分别显示布局推导与存储测量，横轴从零开始。

## 4. 结果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../site_src/assets/fig-cache-measured-dark.svg">
  <img class="fig" alt="六次启动的预测与实测缓存池逐次重合；相同预算下长度 2048 和 8192 的池大小接近，预算提高后池扩大到约 23.26 GiB" src="../../site_src/assets/fig-cache-measured-light.svg">
</picture>

六次预测均与存储测量一致；图中池大小的主要分组来自预算比例，而非请求长度扩大四倍。

[Spark] DGX Spark，Qwen3.5-9B bf16。vLLM `0.17.1+a03ca76a.nv26.03.46967107`，NGC `26.03-py3`。其余条件见 §3.1。六次启动总跨度为 9 min 23 s，不含首次环境准备。

[逐次结果与布局数据](results/results.csv)：

| 最大长度 | 预算比例 | 重复 | 块数 | 预测池 GiB | 实测池 GiB | 字节误差 |
|---|---|---|---|---|---|---|
| 2048 | 0.25 | 1 | 695 | 11.199 | 11.199 | 0% |
| 2048 | 0.25 | 2 | 687 | 11.070 | 11.070 | 0% |
| 8192 | 0.25 | 1 | 703 | 11.328 | 11.328 | 0% |
| 8192 | 0.25 | 2 | 694 | 11.183 | 11.183 | 0% |
| 8192 | 0.35 | 1 | 1445 | 23.284 | 23.284 | 0% |
| 8192 | 0.35 | 2 | 1442 | 23.235 | 23.235 | 0% |

误差由完整字节数计算，未使用表中舍入后的 GiB。首轮预测为 12 024 545 280 字节，底层存储计数也是这个值。这个核对使用已知启动块数，验证的是分配布局。它不是启动前预测整个进程的峰值。

固定预算比例时，两种最大长度的池大小区间重叠。两轮测量不能确认其中的细微差异。最大长度增大四倍，没有对应四倍的池分配。

固定最大长度时，增加预算比例使缓存池扩大。长度 8192 的低预算两轮均值为 11.255 GiB，高预算为 23.260 GiB，约增加 12.004 GiB。这个差值接近 §2.6 的 12.169 GiB 预算增量。两者并不要求严格相等，缓存之外的运行开销也占用预算。启动探测存在波动，不能把两轮小数差异直接归因于请求长度。

第一轮还记录了以下不同口径：

| 项目 | 值 |
|---|---|
| 模型加载分配 | 16.803 GiB |
| 缓存张量存储 | 11.199 GiB |
| CUDA 已分配张量内存 | 28.075 GiB |
| CUDA 分配器保留内存 | 28.447 GiB |
| 日志报告 token 容量 | 91 344 |
| 长度 2048 时的缓存并发估算 | 99.29 |
| 调度序列数上限 | 64 |

CUDA 总分配包含模型和其他张量，分配器保留内存又包含未使用的部分。两者都不能直接当作 KV cache。表中 28.075 GiB 已分配内存高于模型与缓存之和，也说明进程还有其他张量。

日志容量和并发估算可分别验算：$\lfloor695/4\rfloor\times528=91344$，$695/(4+3)\approx99.29$。前者按组报告 token，后者按完整请求所需页数计算。服务的序列上限仍为 64，这里没有验证并发 99 的实际执行。

六轮均生成了 16 个 token，前后的缓存存储字节数全部相同。这说明本次测到的是预分配池。逐请求有效数据量与页数上界仍需按 §2 分别计算。

## 5. 踩坑

### 把全部层数代入普通 KV 公式

核对模型配置时，全注意力层计数为 8。继续读取缓存规格，另外 24 层出现了两种状态张量，其中递推状态使用 fp32。只按 32 层 bf16 普通 KV 计算，会同时混淆层类型与 dtype。

更容易误判的是用日志容量反推字节数。§2.5 的数值巧合可使错误公式看起来接近实测。核对因此分成三步：从配置数全注意力层，从运行时规格数状态，再从底层存储数整池。三处对象一致后，才比较预测和测量。

### 把统一内存的 N/A 当成零

本次 `nvidia-smi` 的内存栏返回 `N/A`。它没有给出可用于核对的显存字节数。实验改用缓存张量的底层存储计数，并单独记录 CUDA 分配器指标。

计数还需要按存储地址去重。混合缓存中的多个张量视图可以共用存储。如果逐张量相加，同一块内存可能被重复计算。[探针](code/cache_probe.py) 保留每个存储地址及字节数，再求和。§4 的实测池一列来自这一步，不来自设备监控栏。

### 退出阶段仍有运行库提示

初次探针在写出结果后，出现 NCCL 进程组销毁提示和引擎退出消息。脚本随后加入显式引擎关闭。各次容器均正常返回，下一次预检没有遗留 GPU 计算进程。

这些日志保留在原始运行目录中。生成成功和退出日志应分别检查，不能仅凭最后一行判断测量是否完成。

### 缓存并发估算不等于已验证并发

本节只生成短请求，没有实际同时运行 99 条完整长度请求。日志中的 99.29 是布局估算，执行上限仍为 64。day 04 才测量客户端并发及其延迟。

## 6. 延伸

重读混合缓存管理器文档的不同状态页大小与内存布局两节。[^hybrid] 对照 `MambaSpec` 的状态形状、dtype 和保留模式。[^cache-spec]

下一步固定服务参数，只增加客户端并发。需要同时记录输出吞吐、首 token 延迟和每 token 耗时，见 day 04。

[^qwen-config]: Qwen3.5-9B，[固定 revision 的 config.json](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)，`text_config.layer_types`、`num_key_value_heads`、`head_dim` 和线性注意力参数。
[^qwen-card]: Qwen3.5-9B，[固定 revision 的模型卡](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md)，Qwen3.5 Highlights 的 Efficient Hybrid Architecture。具体缓存字节以本次 vLLM 解析结果为准。
[^cache-spec]: vLLM v0.17.1，[缓存布局定义](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/kv_cache_interface.py#L64-L121)，以及 [MambaSpec 的页大小与最大占用](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/kv_cache_interface.py#L274-L300)。
[^hybrid]: vLLM v0.17.1，[Hybrid KV Cache Manager](https://docs.vllm.ai/en/v0.17.1/design/hybrid_kv_cache_manager/)，Allocation 的 Case 4 与 Implementation 的 Memory Layout。
[^cache-layout]: vLLM v0.17.1，[共享存储池布局](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/core/kv_cache_utils.py#L1120-L1151)与[块数预算](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/core/kv_cache_utils.py#L820-L851)。这里固定单设备，未覆盖块数、改变布局或启用其他缓存模式。
[^capacity]: vLLM v0.17.1，[token 容量报告](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/core/kv_cache_utils.py#L1292-L1314)与[缓存最大并发估算](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/core/kv_cache_utils.py#L799-L817)。
[^ngc]: NVIDIA，[vLLM Release 26.03](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-26-03.html)，Contents of the vLLM container 与 Known Issues。完整构建版本以上述实际运行输出为准。
[^budget]: vLLM v0.17.1，[Engine Arguments 的 gpu-memory-utilization](https://docs.vllm.ai/en/v0.17.1/configuration/engine_args/#--gpu-memory-utilization)，以及[工作进程的内存探测与预算扣除](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/worker/gpu_worker.py#L352-L425)。
