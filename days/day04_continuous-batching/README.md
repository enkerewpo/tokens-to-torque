# Day 04 · 并发增加后，吞吐和延迟怎样变化

> **Phase** 1 · serving
> **日期** 2026-12-08 · **机器** DGX Spark · [Spark] · **耗时** 约 33 min，环境准备另计

固定模型、输入长度和输出长度，分别设置 1、4、16、64 的客户端并发上限。每个配置运行两轮，记录输出吞吐、TTFT 和 TPOT，再画出吞吐与延迟的关系。

你会做这几件事：

- 说明连续批处理怎样安排每一轮模型执行。
- 区分客户端并发上限、到达速率和引擎批大小。
- 用同一组随机请求比较四个并发配置。
- 将客户端统计与服务端计数分开核对。
- 从已测配置中找出未被其他点支配的配置。

产出是扫描脚本、逐轮 CSV 和一张帕累托曲线。测量范围是有限请求集合，不包含长期稳定性结论。

## 1. 为什么要学这个

day 03 计算了 KV cache 的容量。容量决定能保留多少上下文，却不能直接给出服务吞吐。即使缓存足够，请求仍需要共享模型执行时间。

单请求延迟也不能推出多请求表现。并发变化后，批处理、排队和每轮执行时间都可能变化。需要同时记录吞吐与延迟，才能比较不同配置。

## 2. 背景

### 2.1 连续批处理每轮重新安排请求

**连续批处理**（continuous batching）按模型迭代安排请求。每轮结束后，已完成的请求退出。调度器根据 token 配额和 KV cache 余量，安排下一轮请求。新请求不必等待整批生成结束。vLLM 将其列为服务能力。[^home]

批处理可以让多条请求共用一次模型执行。以线性层为例，单条请求的 decode 计算可写为 $y=Wx$。其中 $W\in\mathbb{R}^{m\times d}$，$x\in\mathbb{R}^{d}$。把 $B$ 条请求的向量按列排列，得到 $X\in\mathbb{R}^{d\times B}$：

$$
Y=WX,\qquad Y\in\mathbb{R}^{m\times B}.
$$

这个等式逐列成立，第 $i$ 列仍是 $Wx_i$。实现可以复用读入的权重，分摊部分执行开销。实际加速取决于批大小、算子和硬件。等式本身不给出固定加速倍数。

vLLM 支持分块预填充（chunked prefill）。长提示可分成多轮计算，与 decode 放入同一批。官方调优文档说明了相应的 token 预算。[^chunk] 因此，一批中的请求数与 token 数需要分别记录。

客户端并发上限增加，不表示每轮 GPU 执行都会包含同样多的请求。调度还受缓存容量、序列上限和 token 配额约束。

### 2.2 并发上限与到达速率

**并发数**（concurrency）是已经发出、尚未完成的请求数。设客户端并发上限为 $C$。闭环负载（closed-loop load）先发出至多 $C$ 条请求。每完成一条，再补发一条，直到请求集合耗尽。

到达速率（arrival rate）记为 $\lambda$，单位为请求每秒。按时间表发出请求，且不依赖前一条何时完成，称为开环负载（open-loop load）。服务跟不上时，未完成请求会累积。

`--request-rate inf` 配合有限的 `--max-concurrency`，可构造闭环负载。客户端始终尝试补足允许的并发数。有限的 `--request-rate` 则控制请求到达时间。两者同时设置时，实际发出速率可能低于目标速率。[^load]

`--max-concurrency` 是客户端约束。服务端 `--max-num-seqs` 是引擎约束。客户端已经发出的请求，可能仍在服务端等待。不能把两处上限当成同一个批大小。

### 2.3 请求有限时，负载有开始和结束

每轮正式测量共发送 $M=64$ 条请求。并发上限依次设为 $C\in\{1,4,16,64\}$。这是实验设计中的请求数和配置数，不是实测结果。

当 $C=1$ 时，请求依次完成。当 $C<M$ 时，客户端可以多次补发。最后一批请求逐渐结束后，并发数会下降。

当 $C=M=64$ 时，全部请求构成一轮有限波次。客户端不会继续补发新请求。总时长包含最初发出请求和最后等待完成的阶段，不能将其视为长期保持并发 64 的稳态吞吐。

四组配置使用同样的有限请求数，便于保持工作总量一致。曲线描述的是这项实验的行为。长期保持固定负载，需要另设持续时间和稳态测量区间。

### 2.4 TTFT 与 TPOT 的测量位置

对一条成功请求，设 $t_0$ 为客户端开始发送请求前的计时时刻。$t_1$ 为收到首段生成输出的时刻，$t_f$ 为收到全部输出的时刻。输出 token 数记为 $N$。

客户端任务先等待并发许可，再进入请求函数。$t_0$ 在获得许可后、发送 HTTP 请求前记录。因此 TTFT 和 E2E 包含服务端等待，不包含等待客户端并发许可的时间。[^client-timing]

首 token 延迟（time to first token，TTFT）与端到端延迟（end-to-end latency，E2E）定义为：

$$
\operatorname{TTFT}=t_1-t_0,\qquad \operatorname{E2E}=t_f-t_0.
$$

当 $N>1$ 时，每输出 token 耗时（time per output token，TPOT）为：

$$
\operatorname{TPOT}=\frac{\operatorname{E2E}-\operatorname{TTFT}}{N-1}.
$$

vLLM 的 benchmark 先逐请求计算 TPOT，再汇总。只生成一个 token 的请求不进入其 TPOT 统计。[^metrics] TTFT 包含客户端观测到的排队、输入处理和首段生成时间。仅凭 TTFT 无法定位变慢的环节。

并发较低时，整轮可能持续较长时间，每条请求的 TTFT 仍然较短。前者包含整个请求集合依次完成的时间，后者从单条请求获得并发许可后开始计时。闭环结果不能直接说明独立开环到达流下的请求延迟。

token 间延迟（inter-token latency，ITL）记录相邻流式输出的间隔。一段输出可能包含多个 token。ITL 的样本与逐请求 TPOT 的样本不同。

本节同时保留均值和第 95 百分位数（95th percentile，P95）。均值汇总全部样本。P95 描述分布中较慢的一端，具体值取决于样本和百分位计算方法。

### 2.5 吞吐与帕累托前沿

设一次测量的总时长为 $T$，成功请求集合为 $S$。第 $i$ 条成功请求输出 $N_i$ 个 token。输出吞吐为：

$$
q=\frac{\sum_{i\in S}N_i}{T}.
$$

其单位是 token/s。请求吞吐为 $|S|/T$。包含输入 token 的总吞吐又是另一个指标。vLLM 分别报告这些量。[^throughput]

每轮测量产生一个点 $(q,\ell)$。两幅子图分别使用 P95 TTFT 和 P95 TPOT 作为延迟 $\ell$。每幅子图内保持同一种统计量。

若 $q_A\ge q_B$ 且 $\ell_A\le\ell_B$，至少一个不等式严格成立，就称配置 $A$ 支配配置 $B$。未被已测配置支配的点构成帕累托前沿（Pareto frontier）。这是定义，不保证存在唯一最优点。

前沿只对已测集合成立。图中点是两轮均值，误差线表示两轮范围，不是置信区间。逐轮值保留在 CSV 中。两幅图的前沿分别计算，不表示存在唯一最优配置。

## 3. 动手

### 3.1 固定服务与软件版本

实验使用 Qwen3.5-9B，权重精度为 bf16。模型版本固定为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。输入采用原始补全接口 `/v1/completions`，不附加聊天模板。

客户端在同一 DGX Spark 的服务容器内运行，HTTP 地址使用 `localhost`。这些延迟不包含跨机器网络通信。容器为 NGC `26.03-py3`。以下版本字符串来自实际环境记录：

| 组件 | 版本 |
|---|---|
| vLLM | `0.17.1+a03ca76a.nv26.03.46967107` |
| PyTorch | `2.11.0a0+a6c236b9fd.nv26.03.46836102` |
| Transformers | `4.57.5` |
| 容器 CUDA | `13.2` |

服务固定以下参数。扫描过程中只改变客户端并发上限。

| 参数 | 设置 | 作用 |
|---|---|---|
| `max-model-len` | `8192` | 限制单条序列长度 |
| `gpu-memory-utilization` | `0.35` | 设置引擎设备内存预算比例 |
| `max-num-seqs` | `64` | 限制引擎同时调度的序列数 |
| `max-num-batched-tokens` | `2048` | 限制一轮调度的 token 数 |
| 执行方式 | eager | 固定本实验的执行配置 |
| 前缀缓存 | 关闭 | 避免重复请求复用前缀计算 |
| 输入模态 | 仅文本 | 固定输入处理路径 |
| 服务端 seed | `42` | 固定对应的随机数状态 |

这是特定环境下的测量配置，不是通用调优建议。eager 结果也不能直接代表启用图执行后的性能。

### 3.2 设置本地路径

以下命令均从仓库根目录运行。`MODEL_DIR` 指向已经下载的固定版本权重。原始日志写入当天的 `private/`，公开结果由导出脚本另行生成。

```bash
export MODEL_DIR="$HOME/path/to/Qwen3.5-9B"
export RUN_ROOT="$PWD/private/week1"
export RUN_DIR="$RUN_ROOT/server"
export NAME=t2t-week1
mkdir -p "$RUN_ROOT"
```

这些路径是本地示例。`RUN_ROOT` 需在后续测量与导出时保持一致。

### 3.3 确认同一服务正在运行

day 03 的缓存探针结束后，各次容器均已退出。本节启动独立的常驻服务。若已为本实验启动同配置实例，应核对配置后沿用该实例。

```bash
bash common/serve_spark.sh
```

脚本应记录启动配置与软件版本。执行扫描前，需要确认模型、精度和各项预算与 §3.1 一致。

服务从 day 04 持续保留到 day 06。切换教程时不重新启动，避免把进程重启变成未记录的变量。

### 3.4 固定请求集合与预热

公共 benchmark 包装器使用 `vllm bench serve`。其固定参数如下。

| 参数 | 设置 |
|---|---|
| backend | `vllm` |
| endpoint | `/v1/completions` |
| dataset | `random` |
| input tokens | `256` |
| output tokens | `128` |
| random range ratio | `0` |
| benchmark seed | `42` |
| request rate | `inf` |
| ignore EOS | 开启 |
| warmup requests | `4` |
| formal requests | `64` |
| ready-check timeout | 默认 `0` |

范围比例为零，用于固定输入输出长度设置。`ignore EOS` 用于避免结束 token 提前终止输出。仍需用实际 token 计数核对长度，不能只看参数表。[^random]

本配置不传 `temperature` 等采样参数。采样行为沿用固定版本与模型的默认配置，不能将其写成 `temperature=0`。实验也不要求输出文本逐 token 相同。

每轮先执行四条预热请求，再发送 64 条正式请求。预热不计入正式客户端数字，但会进入服务端请求计数。默认 readiness 检查关闭，没有额外的第五条检查请求。[^warmup]

### 3.5 扫描四个并发上限

扫描脚本对四个并发配置各运行两轮。原始结果按 `day04-c1`、`day04-c4`、`day04-c16`、`day04-c64` 分组保存。

```bash
bash days/day04_continuous-batching/code/sweep.sh
```

应保留全部八轮的客户端结果与日志。若一轮失败，应记录失败原因；不能只保留成功或较快的轮次。

脚本的客户端并发上限不改变服务端的序列上限。每组比较使用同一个运行中的服务。

### 3.6 导出逐轮 CSV

导出器按 tag 汇总结果，并要求每个 tag 有两轮记录。它把供分析的标量字段写入公开 CSV。

```bash
python3 common/serving_results.py \
  --run-root "$RUN_ROOT" \
  --tag day04-c1 --tag day04-c4 \
  --tag day04-c16 --tag day04-c64 \
  --repeats 2 \
  --output days/day04_continuous-batching/results/results.csv
```

`results.csv` 应包含八轮记录。核对每轮的 `failed`、`num_prompts` 和实际输出计数，再解释性能。

| CSV 字段 | 含义 |
|---|---|
| `output_tok_s` | 正式测量的输出 token 吞吐 |
| `mean_ttft_ms`、`p95_ttft_ms` | 逐请求 TTFT 的均值与 P95 |
| `mean_tpot_ms`、`p95_tpot_ms` | 逐请求 TPOT 的均值与 P95 |
| `p95_e2el_ms` | 逐请求端到端延迟的 P95 |
| `failed` | 失败请求数 |
| `num_prompts` | 正式请求数 |
| `trace_temperature_max_c` | 整个 tag 遥测中的最高温度 |

温度列覆盖该 tag 的预热和两轮测量。它不是每轮单独计时区间的最高温度。同一 tag 的两行可以出现相同温度值，解释时必须保留这个范围。

### 3.7 画吞吐与延迟曲线

绘图需要已安装 Matplotlib 的 Python 环境。本次使用 Matplotlib 3.10.8。绘图脚本只读取清理后的 CSV，不运行模型。横轴分别使用 P95 TTFT 和 P95 TPOT，纵轴为输出吞吐。每个点对应两轮均值，误差线表示两轮范围。绿色线连接按均值计算的帕累托前沿。蓝线是 day 06 预先选择的延迟门槛。

```bash
python scripts/plot_week1.py --day 04
```

目标文件为 `days/day04_continuous-batching/results/pareto.png`。需要检查坐标单位、图例和逐轮范围，再判断哪些均值点互相支配。

## 4. 结果

[Spark] DGX Spark，Qwen3.5-9B bf16。vLLM `0.17.1+a03ca76a.nv26.03.46967107`，NGC `26.03-py3`。服务与负载条件见 §3。八轮客户端命令的总跨度为 32 min 22 s，包含客户端启动和预热。

[逐轮数值](results/results.csv)包含均值、P95 和实际 token 计数。下面每行对应一轮，吞吐单位为 token/s，延迟单位为 ms。

| 客户端并发 | 轮次 | 输出吞吐 | P95 TTFT | P95 TPOT | 失败数 |
|---|---|---|---|---|---|
| 1 | 1 | 12.82 | 130.86 | 77.71 | 0 |
| 1 | 2 | 12.81 | 131.70 | 77.72 | 0 |
| 4 | 1 | 52.21 | 320.27 | 75.04 | 0 |
| 4 | 2 | 52.12 | 321.31 | 75.10 | 0 |
| 16 | 1 | 152.11 | 9140.62 | 148.05 | 0 |
| 16 | 2 | 179.88 | 1078.92 | 86.72 | 0 |
| 64 | 1 | 410.89 | 4832.27 | 147.33 | 0 |
| 64 | 2 | 411.49 | 4841.90 | 147.06 | 0 |

512 条正式请求全部成功，每条输入 256、输出 128 个 token。每轮服务端计数增加 68 条，其中四条为预热请求。导出脚本同时核对了输入与输出 token 总数。

并发由 1 增至 4，输出吞吐均值由 12.816 升至 52.167 token/s，约为原来的 4.07 倍。两轮之间的吞吐变化较小。这组测量中，P95 TTFT 增加，P95 TPOT 则略低。

并发 64 的输出吞吐均值为 411.188 token/s。对应 P95 TTFT 均值为 4.837 s，P95 TPOT 均值为 147.19 ms。较高吞吐需要与这些延迟一起阅读。

![两轮均值与逐轮范围构成的吞吐延迟图](results/pareto.png)

深色点为两轮均值，浅色点为逐轮值，误差线为观测范围。绿色线仅连接按均值计算的未被支配点。它不表示中间配置已经测量，也不表示长期稳定的最优前沿。两幅子图分别选择一种延迟口径。

并发 16 的首轮 P95 TTFT 为 9.141 s，次轮为 1.079 s。这个差异不能用均值隐藏。它的 TTFT 范围覆盖了并发 64 的 TTFT 值，说明仅凭两轮均值确定前沿还不充分。

按 day 06 预设的 TTFT 与 TPOT 门槛，并发 1 和 4 的两轮均通过。并发 4 在通过的配置中具有更高输出吞吐。该选择只对这组负载和门槛成立。


## 5. 踩坑

### 并发 16 的首轮明显偏慢

两轮的 P95 TTFT 相差很大。对应运行没有失败请求，日志也没有给出已确认的单一原因。原始数值与日志全部保留。

四条预热本身至多产生四条并发，不能保证覆盖后续的全部执行形状。本次没有为首轮差异另设定位对照，因此不把它归因为某一种编译或调度行为。也没有把较慢的一轮事后改记为预热。


### 5.1 服务端请求数多于正式请求数

预热请求经过真实服务，因此服务端计数包含它们。客户端正式统计从预热结束后开始。两处请求数不同，需要先对齐计数区间，再判断是否漏记。

本配置的 readiness 检查关闭。若后续更改检查参数，应重新核对检查请求的数量，不能沿用原来的计数解释。

### 5.2 并发增加不能单独证明调度机制的因果效果

四组实验均使用同一种连续批处理调度。增加并发同时改变了可合并的请求数与排队行为。结果能说明该服务对并发的响应，却没有静态调度对照组。

要单独比较两种调度，需固定其他条件并更换调度方案。本节不据此报告连续批处理相对静态批处理的加速倍数。

### 5.3 输出长度和失败数会改变比较对象

输出 token 总数不同，意味着实际执行的工作量不同。失败请求还可能缩短等待时间。吞吐变化需要连同实际 token 数与失败数一起解释。

固定长度和忽略结束 token 是负载设计。它不代表真实对话的长度分布。结论应写明输入 256、输出 128 的实验条件。

### 5.4 较少请求限制尾部统计的解释

每轮只包含有限个请求。P95 会受其中少数较慢请求影响。两轮扫描可以观察重复差异，不能据此保证线上尾部延迟。

跨并发组的温度和运行顺序也可能影响结果。遥测用于保留相关证据，不能仅凭温度与延迟同时变化就断定因果关系。

## 6. 延伸

重读分块预填充说明，核对 token 预算与调度的关系。[^chunk] 再按负载模式说明，区分到达速率与客户端并发约束。[^load]

day 05 固定并发配置，重复运行三次。需要回答的是：输入相同、进程相同，吞吐和延迟仍会相差多少？

[^home]: vLLM v0.17.1 官方文档，[首页的性能能力列表](https://docs.vllm.ai/en/v0.17.1/)，包含连续批处理。
[^chunk]: vLLM v0.17.1 官方文档，[Optimization and Tuning，Chunked Prefill](https://docs.vllm.ai/en/v0.17.1/configuration/optimization/#chunked-prefill)。
[^load]: vLLM v0.17.1 官方文档，[Benchmark CLI，Load Pattern Configuration](https://docs.vllm.ai/en/v0.17.1/benchmarking/cli/#load-pattern-configuration)；[bench serve，max-concurrency](https://docs.vllm.ai/en/v0.17.1/cli/bench/serve/#--max-concurrency)。
[^metrics]: vLLM v0.17.1 官方实现，[serve.py，calculate_metrics，L442–L451](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L442-L451)。采用客户端 benchmark 的计时区间，不与服务端 `/metrics` 混用。
[^client-timing]: vLLM v0.17.1 官方实现，[serve.py，并发许可与请求函数调用，L777–L787](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L777-L787)；[endpoint_request_func.py，发送前开始计时，L191–L196](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/lib/endpoint_request_func.py#L191-L196)。
[^throughput]: vLLM v0.17.1 官方实现，[serve.py，calculate_metrics，L563–L569](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L563-L569)。
[^random]: vLLM v0.17.1 官方文档，[bench serve，random dataset options](https://docs.vllm.ai/en/v0.17.1/cli/bench/serve/#random-dataset-options)。
[^warmup]: vLLM v0.17.1 官方实现，[serve.py，预热，L705–L728](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L705-L728)；[正式计时，L789](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L789)。
