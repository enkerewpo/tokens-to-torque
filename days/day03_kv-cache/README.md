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

day 02 已经找到分配缓存的管理器。启动日志还留下两个问题：缓存能放多少 token，最大并发又是多少。回答之前，需要先确定公式计算的是哪一块内存。

Qwen3.5-9B 混合使用两种注意力。把全部层都当成普通注意力，会得到错误的逐请求估算。缓存池又是预先分配的，进程占用不能直接当作当前请求的 KV 大小。

## 2. 背景

### 2.1 普通 KV 保存什么

**键值缓存**（key-value cache，KV cache）保存注意力层已经算出的 K 和 V。设历史长度为 $S$，KV head 数为 $H_{\mathrm{KV}}$。每个 head 的维数为 $d$。一层的 K 和 V 都是形状为 $S\times H_{\mathrm{KV}}\times d$ 的张量。

生成下一个 token 时，只需计算新位置的 K 和 V。历史位置的结果从缓存读取。注意力与历史位置之间的运算仍然需要执行。

设全注意力层数为 $L_{\mathrm{full}}$。每个缓存元素占 $b$ 字节。有 $B$ 条请求，第 $i$ 条保存 $S_i$ 个位置。全注意力 KV 的逻辑数据量为：

$$
M_{\mathrm{KV}}=2L_{\mathrm{full}}H_{\mathrm{KV}}db\sum_{i=1}^{B}S_i.
$$

系数 2 分别对应 K 和 V。其余因子来自张量元素计数。各请求等长时，$\sum_i S_i=BS$。这个式子没有计入权重、工作区、填充和空闲页。

**分组查询注意力**（grouped-query attention，GQA）允许多个查询 head 共用 K 和 V。公式应使用 KV head 数，不能使用查询 head 数。

### 2.2 这个模型只有八层普通 KV

全注意力（full attention）为每个历史位置保存 K 和 V。模型配置列出了各层类型。Qwen3.5-9B 的文本部分有 32 层，其中全注意力层为 8 层。其余 24 层使用线性注意力（linear attention）。[^qwen-config]

全注意力部分有 4 个 KV head，每个 head 的维数为 256。bf16 每个元素占 2 字节。代入上式可得：

$$
\frac{M_{\mathrm{KV}}}{\sum_i S_i}
=2\times8\times4\times256\times2
=32768\ \mathrm{bytes/token}.
$$

因此，全注意力部分每个历史位置需要 32 KiB。这里使用 $1\ \mathrm{KiB}=2^{10}$ 字节，$1\ \mathrm{MiB}=2^{20}$ 字节，$1\ \mathrm{GiB}=2^{30}$ 字节。

32 KiB 只覆盖全注意力部分，还不能代表整个模型的缓存。

### 2.3 线性注意力保存递推状态

Qwen3.5 的线性注意力使用门控 Delta 网络（Gated DeltaNet）。历史信息累积到递推状态（recurrent state）中。它不为每个历史位置保存一份普通 K 和 V。模型卡说明了混合结构，实际状态布局由运行版本决定。[^qwen-card]

本次运行解析出的每层状态有两项：

$$
X_{\mathrm{conv}}:\ (3,8192),\quad \mathrm{bf16},
\qquad
X_{\mathrm{rec}}:\ (32,128,128),\quad \mathrm{fp32}.
$$

第一项是卷积状态，第二项是递推状态。两项的 dtype 不同。单层有效字节数为：

$$
M_{\mathrm{state,layer}}
=3\times8192\times2+32\times128\times128\times4
=2146304\ \mathrm{bytes}.
$$

24 层合计 49.125 MiB。这是由实测布局推导的有效数据量，不含页填充。状态形状和 dtype 保存在 §4 的 CSV 中。

本次 `mamba_cache_mode=none`，每条请求为每层保留一个状态页。其他缓存模式的保留规则不同，不能沿用这个数量。vLLM 用 `MambaSpec` 表示这种缓存布局；名称不表示模型采用了 Mamba 的全部结构。[^cache-spec]

### 2.4 全注意力块为什么包含 528 个 token

缓存页（cache page）是管理器分配和回收的单位。vLLM 的混合缓存管理器要求各组使用相同的页字节数。全注意力页与状态页因此需要对齐。[^hybrid]

单个全注意力层，每个 token 的 K 和 V 占：

$$
2\times4\times256\times2=4096\ \mathrm{bytes}.
$$

状态有效字节数相当于 524 个这样的 token。实际启动选择了 528 个 token 的注意力块。对应页大小为：

$$
P=528\times4096=2162688\ \mathrm{bytes}.
$$

状态页填充到同样的大小，每层多出 16384 字节。因此，状态有效数据是 49.125 MiB，24 个状态页则是 49.5 MiB。两个数对应不同的统计口径。

本次布局有四组，每组八层：三组状态缓存，一组全注意力缓存。管理器建立八个共享存储池。每个池供各组中的一层使用，各组通过不同块位置分配空间。[^cache-layout]

设 `num_blocks` 为 $N_b$，每组最大层数为 $m$。各组页大小相同时，缓存池分配量为：

$$
M_{\mathrm{pool}}=mN_bP.
$$

本次 $m=8$。不能再把组数乘进去。四组共享这些块，每组没有各自独占 $N_b$ 块。

### 2.5 日志容量和逐请求占用的区别

这个版本报告的 token 容量为：[^capacity]

$$
T_{\mathrm{report}}
=\left\lfloor\frac{N_b}{G}\right\rfloor B_{\min}.
$$

$G$ 是缓存组数，$B_{\min}$ 是各组最小块长。本次分别为 4 和 528。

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

这不是服务实际执行的并发数。调度器还受 `max_num_seqs` 限制。本节固定为 64。也不能用 $T_{\mathrm{report}}/S$ 替代上式。[^capacity]

这里还有一个容易误判的数值巧合。用缓存池除以报告 token 容量，约为 128 KiB/token。把全部 32 层代入普通 KV 公式，也会得到 128 KiB/token。两者接近，来自分组与页布局。它不能证明 24 层线性注意力都保存了普通 KV。

### 2.6 两个启动参数控制什么

`max_model_len` 限制一条请求的提示与输出总长度。`gpu_memory_utilization` 决定引擎使用的设备总内存预算比例。它使用设备总量作为基数。

设设备总内存为 $M_{\mathrm{total}}$，预算比例为 $u$。引擎先从 $uM_{\mathrm{total}}$ 中扣除模型加载与运行开销，再确定缓存预算。[^budget] 缓存块数由可用预算和页布局决定。[^cache-layout]

DGX Spark 的 CPU 与 GPU 共享内存。剩余系统内存也要供其他进程使用。预算比例不能当成进程启动时空闲内存的比例。

固定 $u$ 时，增大请求长度不等于按比例增大整个缓存池。最大长度还会影响启动探测和逐请求容量，仍须查看实测结果。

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

## 4. 结果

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

误差由完整字节数计算，未使用表中舍入后的 GiB。这个核对已知启动块数后的分配布局，不是启动前预测整个进程的峰值。

固定预算比例时，两种最大长度的池大小区间重叠。两轮测量不能确认其中的细微差异。最大长度增大四倍，没有对应四倍的池分配。

固定最大长度时，增加预算比例使缓存池扩大。低预算两轮均值为 11.255 GiB，高预算为 23.260 GiB。启动探测存在波动，不能把两轮小数差异直接归因于请求长度。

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

CUDA 总分配包含模型和其他张量，分配器保留内存又包含未使用的部分。两者都不能直接当作 KV cache。

六轮均生成了 16 个 token，前后的缓存存储字节数全部相同。这说明本次测到的是预分配池。逐请求有效数据量与页数上界仍需按 §2 分别计算。

## 5. 踩坑

### 把全部层数代入普通 KV 公式

该模型只有八层全注意力。其他层的状态还使用了 fp32。只按 32 层 bf16 普通 KV 计算，会同时混淆层类型与 dtype。

更容易误判的是用日志容量反推字节数。§2.5 的数值巧合可使错误公式看起来接近实测。必须先写清计算对象。

### 把统一内存的 N/A 当成零

本次 `nvidia-smi` 的内存栏返回 `N/A`。它没有给出可用于核对的显存字节数。实验改用缓存张量的底层存储计数，并单独记录 CUDA 分配器指标。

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
