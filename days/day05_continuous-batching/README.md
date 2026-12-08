# Day 05 · 并发增加后，吞吐和延迟怎样变化

> **Phase** 1 · serving
> **日期** 2026-12-08 · **机器** DGX Spark · [Spark] · **耗时** 约 33 min，环境准备另计

沿用 day 04 的比较方法，固定模型、输入长度、输出长度和预热规则。分别检查客户端并发上限为 1、4、16、64 的逐轮记录，画出吞吐与延迟的关系。本节数据测于三轮协议建立之前，每个配置只有两轮。

你会做这几件事：

- 说明连续批处理怎样安排每一轮模型执行。
- 区分客户端并发上限、到达速率和引擎批大小。
- 用同一组随机请求比较四个并发配置。
- 将客户端统计与服务端计数分开核对。
- 从已测配置中找出未被其他点支配的配置。

产出是扫描脚本、逐轮 CSV、并发响应图和吞吐延迟图。测量范围是有限请求集合，不包含长期稳定性结论。

## 1. 为什么要学这个

day 04 已说明如何固定条件、核对工作量并保留重复结果。本节用这些方法比较不同并发配置。day 03 的缓存容量只说明上下文能否保留，请求还要共享模型执行时间。

单请求延迟也不能推出多请求表现。更多请求参与同一次矩阵乘法，可以分摊权重读取与执行开销。同时，每轮计算规模会变大，请求也可能等待调度。总输出速度和单条请求的等待时间可以一起增加。

本节固定服务，只改变客户端并发上限。每轮都完成 64 条请求，每条输出 128 个 token。这样，吞吐变化对应同样工作量的完成速度。延迟则回答另一件事：每条已发出的请求，要等多久才开始返回，之后又返回得多快。

已有扫描每个配置包含两轮重复，没有执行 day 04 的三轮协议。并发 16 的首轮 P95 TTFT 为 9.141 s，第二轮为 1.079 s。这正是前一节要求保留逐轮结果以发现的差异。§4 保留全部记录，不将两轮扫描解释成三轮验证。

## 2. 背景

### 2.1 连续批处理怎样补入新请求

**连续批处理**（continuous batching）按模型迭代安排请求。每轮结束后，已完成的请求退出。调度器根据 token 配额和 KV cache 余量，安排下一轮请求。新请求不必等待整批生成结束。vLLM 将其列为服务能力。[^home]

静态批处理（static batching）固定一批请求的成员，整批结束后再处理下一批。请求生成长度不同时，先结束的请求无法在批内换成新请求。连续批处理把重新选择成员的时机移到每步边界。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../site_src/assets/fig-batch-timeline-dark.svg">
  <img class="fig" alt="静态批处理等待当前批次全部完成；连续批处理在步骤边界移除已完成请求，并在资源允许时补入等待请求" src="../../site_src/assets/fig-batch-timeline-light.svg">
</picture>

图中每格表示一次模型执行机会。连续批处理允许后续请求较早加入。是否能加入，还取决于序列数、token 配额和缓存余量。图只说明成员变化，不表示每格在真实运行中耗时相同。

直观上，服务无需把所有请求的生命周期绑定在一起。某条请求仍在生成时，另一条可以结束，第三条可以开始处理提示。这个机制解释了为什么需要逐步调度，而不能只在 HTTP 请求到达时分好整批。

§3 的实验使用固定输入输出长度。所有配置都启用同一种调度，因此没有单独测量图中两种方案的速度差。本节测量的是这项服务对并发上限变化的响应。

### 2.2 合并请求为什么可能提高吞吐

批处理可以让多条请求共用一次模型执行。以线性层为例，单条请求的 decode 计算可写为 $y=Wx$。其中 $W\in\mathbb{R}^{m\times d}$，$x\in\mathbb{R}^{d}$。把 $B$ 条请求的向量按列排列，得到 $X\in\mathbb{R}^{d\times B}$：

$$
Y=WX,
\qquad
X=[x_1,\ldots,x_B],
\qquad
Y=[Wx_1,\ldots,Wx_B]\in\mathbb{R}^{m\times B}.
$$

这个等式逐列成立，不改变各条请求的线性变换。变化的是执行形状：矩阵乘向量变成矩阵乘矩阵。实现可以复用读入的权重，分摊部分执行开销。

设一次只处理 decode 的步骤包含 $B$ 条请求，每条产生一个新 token。该步耗时为 $\Delta t_B$，仅看这一步的输出速率是：

$$
q_{\mathrm{step}}=\frac{B}{\Delta t_B}.
$$

若 $\Delta t_B$ 增长得慢于 $B$，速率就会上升。但矩阵乘法等式不保证这个条件，也不给出固定加速倍数。实际变化取决于批大小、算子和硬件。

因此，“四条一起计算”不能直接推成“四倍速度”。还需要测量每步耗时、排队以及批次开始和结束的影响。§4 用整轮输出总量除以整轮时间，不把上面的单步关系当成测量结果。

### 2.3 prefill 和 decode 怎样共享一步

预填充（prefill）计算提示中的多个位置。解码（decode）在已有上下文后继续计算新位置。vLLM 支持分块预填充（chunked prefill）：长提示可以分成多轮，与 decode 放入同一批。[^chunk]

调度时需要分别数请求和 token。设本步选中 $R$ 条请求，第 $i$ 条分到 $n_i$ 个待计算位置。token 配额为 $K$，序列上限为 $R_{\max}$，需要同时满足：

$$
R\le R_{\max},\qquad \sum_{i=1}^{R}n_i\le K.
$$

本节服务固定 $R_{\max}=64$、$K=2048$。decode 请求通常每步安排一个位置；prefill 请求可能安排多个。因此，64 条序列与 2048 个 token 是两种上限。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../site_src/assets/fig-mixed-step-dark.svg">
  <img class="fig" alt="同一模型步骤可以包含多个请求的 decode token 和一段 prefill；请求数量与安排的 token 总数分别受序列上限和 token 配额约束" src="../../site_src/assets/fig-mixed-step-light.svg">
</picture>

用一组配额算例说明这一区别。若已给 16 条 decode 请求各安排一个位置，还剩 $2048-16=2032$ 个 token 配额。一条尚需计算 4000 个位置的长提示，最多能使用这些剩余配额。后续位置留到其他步骤。

这个算例只做 token 计数，不是本次测得的调度轨迹。本次实际提示长度固定为 256。若一步中没有其他工作，仅按 token 配额计算，$2048/256=8$ 条完整提示即可用完配额。客户端并发 64 不表示 64 条提示一定会在同一步完成预填充。

混合调度让两类请求共用模型执行，也使该步的工作量发生变化。某步加入多少 prefill，会影响这一步需要做的计算。仅凭客户端 TTFT 或 TPOT，无法还原每步成员和配额分配。

### 2.4 并发上限与到达速率

**并发数**（concurrency）是已经发出、尚未完成的请求数。设客户端并发上限为 $C$。闭环负载（closed-loop load）先发出至多 $C$ 条请求。每完成一条，再补发一条，直到请求集合耗尽。

到达速率（arrival rate）记为 $\lambda$，单位为请求每秒。按时间表发出请求，且不依赖前一条何时完成，称为开环负载（open-loop load）。服务跟不上时，未完成请求会累积。

两种负载对慢请求的响应不同。闭环中，一条请求结束得更晚，下一条也会更晚发出。开环仍按时间表到达，等待中的请求可能继续增加。因此，同一个服务的闭环延迟不能直接替代线上独立到达请求的延迟。

`--request-rate inf` 配合有限的 `--max-concurrency`，可构造闭环负载。客户端始终尝试补足允许的并发数。有限的 `--request-rate` 则控制请求到达时间。两者同时设置时，实际发出速率可能低于目标速率。[^load]

`--max-concurrency` 是客户端约束。服务端 `--max-num-seqs` 是引擎约束。客户端已经发出的请求，可能仍在服务端等待。两处上限都不能直接当成实际模型批大小。

### 2.5 请求有限时，负载有开始和结束

每轮正式测量共发送 $M=64$ 条请求。并发上限依次设为 $C\in\{1,4,16,64\}$。这是实验设计中的请求数和配置数，不是实测结果。

当 $C=1$ 时，请求依次完成。当 $C=4$ 时，先发出至多四条，完成一条再补发一条。它不要求每四条全部结束后再发下一组。最后一条待发请求进入服务后，客户端不再补发，并发数随请求结束而下降。

当 $C=M=64$ 时，全部请求构成一轮有限波次。客户端不会继续补发新请求。总时长包含最初发出请求和最后等待完成的阶段，不能将其视为长期保持并发 64 的稳态吞吐。

四组配置使用同样的有限请求数，便于保持工作总量一致。每轮输出总量为 $64\times128=8192$ token。提高并发后，这些输出可能在更短时间内完成，但单条请求的返回速度仍可能下降。

曲线描述的是这项有限工作量实验。长期保持固定负载，需要另设持续时间和稳态测量区间。开始、持续处理和收尾阶段对整轮统计的影响见 day 04。

### 2.6 TTFT 与 TPOT 从哪里开始计时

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

分母是 $N-1$，因为首个 token 已经出现在 TTFT 的终点。vLLM 的 benchmark 先逐请求计算 TPOT，再汇总。只生成一个 token 的请求不进入其 TPOT 统计。[^metrics]

本节每条请求都输出 128 个 token。对并发 1 的首轮，CSV 中平均 TTFT 为 128.493 ms，平均 TPOT 为 77.584 ms。使用未舍入值可核对平均 E2E：

$$
\overline{\operatorname{E2E}}
=\overline{\operatorname{TTFT}}+127\,\overline{\operatorname{TPOT}}
\approx9.982\ \mathrm{s}.
$$

这里可以对均值相加，因为每条请求的输出长度都相同。P95 不具备同样的相加规则。TTFT 较慢的请求与 TPOT 较慢的请求可能不同，不能相加两个 P95 来计算 E2E 的 P95。

本节保留均值和第 95 百分位数（95th percentile，P95）。均值汇总全部样本。P95 描述分布中较慢的一端，具体值取决于样本和百分位计算方法。token 间延迟（inter-token latency，ITL）记录相邻流式输出的间隔。一段输出可能包含多个 token，其样本与逐请求 TPOT 不同。

TTFT 包含客户端观测到的排队、输入处理和首段生成时间。仅凭 TTFT 无法定位变慢的环节。并发较低时，整轮可能持续较长时间，每条请求的 TTFT 仍然较短。前者等待整个请求集合完成，后者从单条请求取得并发许可后开始计时。

### 2.7 吞吐与帕累托前沿

设一次测量的总时长为 $T$，成功请求集合为 $S$。第 $i$ 条成功请求输出 $N_i$ 个 token。输出吞吐为：

$$
q=\frac{\sum_{i\in S}N_i}{T}.
$$

其单位是 token/s。请求吞吐为 $|S|/T$。包含输入 token 的总吞吐又是另一个指标。vLLM 分别报告这些量。[^throughput]

并发 4 的首轮完成 8192 个输出 token，用时 156.903 s。因此，$q=8192/156.903\approx52.211$ token/s。这个数是全部请求合计的速度。不能据此声称每条请求每秒返回 52 个 token。

每轮测量产生一个点 $(q,\ell)$。两幅子图分别使用 P95 TTFT 和 P95 TPOT 作为延迟 $\ell$。每幅子图内保持同一种统计量。

若 $q_A\ge q_B$ 且 $\ell_A\le\ell_B$，至少一个不等式严格成立，就称配置 $A$ 支配配置 $B$。未被已测配置支配的点构成帕累托前沿（Pareto frontier）。这是定义，不保证存在唯一最优点。

例如，按两轮均值比较并发 1 和 4，后者吞吐更高，P95 TPOT 也略低。在 TPOT 这张图中，并发 4 支配并发 1。但它的 P95 TTFT 更高，在 TTFT 图中就不能作同样判断。评价哪一种延迟，会改变配置之间的比较关系。

前沿只对已测集合成立。图中点是两轮均值，误差线表示两轮范围，不是置信区间。逐轮值保留在 CSV 中。两幅图的前沿分别计算，不表示存在唯一最优配置。day 06 会在前沿之外加入明确的延迟门槛，选出满足要求的工作点。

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

沿用 day 04 启动的常驻服务。执行扫描前，核对启动记录中的模型、精度和各项预算与 §3.1 一致。

服务从 day 04 持续保留到 day 06。切换教程时不重新启动，避免把进程重启变成未记录的变量。原始测量顺序是先扫描、再做三轮重复；本节保留原始结果，不将教学顺序写成测量顺序。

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

运行名称早于课程重新编号，保留原名以对应原始记录。

```bash
bash days/day05_continuous-batching/code/sweep.sh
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
  --output days/day05_continuous-batching/results/results.csv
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

绘图脚本只读取清理后的 CSV，不运行模型。原始绘图环境使用 Matplotlib 3.10.8；本页改为站点统一样式的 SVG，并提供深浅色版本。并发响应图按并发上限排列结果，吞吐延迟图分别使用 P95 TTFT 和 P95 TPOT 作为横轴。均值点之外同时保留逐轮值和观测范围。

```bash
python scripts/plot_week1.py --day 05
```

目标文件为 `site_src/assets/fig-concurrency-results-{light,dark}.svg` 与 `fig-latency-throughput-{light,dark}.svg`。需要检查坐标单位、图例和逐轮范围，再判断哪些均值点互相支配。吞吐延迟图还标出 day 06 预先选择的延迟门槛。

## 4. 结果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../site_src/assets/fig-concurrency-results-dark.svg">
  <img class="fig" alt="并发 1、4、16、64 的逐轮吞吐和 P95 延迟；吞吐随并发提高，并发 16 的两轮 TTFT 和 TPOT 差异明显" src="../../site_src/assets/fig-concurrency-results-light.svg">
</picture>

总输出吞吐随并发上限提高，但两种延迟没有同步改善，并发 16 的轮间差异也明显大于其他组。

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

并发 16 的输出吞吐均值为 165.997 token/s。并发 64 的均值为 411.188 token/s，对应 P95 TTFT 均值为 4.837 s，P95 TPOT 均值为 147.19 ms。较高吞吐需要与这些延迟一起阅读。

同样的 8192 个输出 token，并发 1 首轮用时 638.827 s，并发 64 首轮用时 19.937 s。整组工作完成得更快，不表示单条请求更快。两轮各自的 P95 E2E 也保存在 CSV 中：并发 1 约为 10 s，并发 64 约为 19.9 s。总体输出速度和单请求完成时间衡量的是不同对象。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../site_src/assets/fig-latency-throughput-dark.svg">
  <img class="fig" alt="输出吞吐对 P95 TTFT 和 P95 TPOT 的两幅关系图，同时展示逐轮值、两轮均值、观测范围、均值帕累托前沿与延迟门槛" src="../../site_src/assets/fig-latency-throughput-light.svg">
</picture>

图中同时标出两轮均值和逐轮值，误差线为观测范围。前沿连线仅连接按均值计算的未被支配点。它不表示中间配置已经测量，也不表示长期稳定的最优前沿。两幅子图分别选择一种延迟口径。

并发 16 的首轮 P95 TTFT 为 9.141 s，次轮为 1.079 s。这个差异不能用均值隐藏。它的 TTFT 范围覆盖了并发 64 的 TTFT 值，说明仅凭两轮均值确定前沿还不充分。

按 day 06 预设的 TTFT 与 TPOT 门槛，并发 1 和 4 的两轮均通过。并发 4 在通过的配置中具有更高输出吞吐。该选择只对这组负载和门槛成立。


## 5. 踩坑

### 5.1 并发 16 的首轮明显偏慢

扫描中，并发 16 的首轮 P95 TTFT 为 9140.618 ms，次轮为 1078.920 ms。P95 TPOT 也从 148.049 ms 变为 86.717 ms。因此，差异同时出现在开始返回和后续生成两处，不能只看吞吐均值。

先核对请求是否失败或输出是否变短。两轮均完成 64 条正式请求，输入输出计数一致。随后检查保留的服务日志，没有确认单一原因。原始数值与日志全部保留。

四条预热本身至多产生四条并发，不能保证覆盖后续的全部执行形状。本次没有为首轮差异另设定位对照，因此不把它归因为某一种编译或调度行为。也没有把较慢的一轮事后改记为预热。


### 5.2 服务端请求数多于正式请求数

预热请求经过真实服务，因此服务端计数包含它们。客户端正式统计从预热结束后开始。两处请求数不同，需要先对齐计数区间，再判断是否漏记。

本次每轮服务端增加 68 条请求，与 $64+4$ 一致。输入 token 增量为 $68\times256=17408$，输出增量为 $68\times128=8704$。客户端正式输出为 $64\times128=8192$。请求数与 token 数分别核对后，额外计数都能由预热解释。

本配置的 readiness 检查关闭。若后续更改检查参数，应重新核对检查请求的数量，不能沿用原来的计数解释。

### 5.3 并发增加不能单独证明调度机制的因果效果

四组实验均使用同一种连续批处理调度。增加并发同时改变了可合并的请求数与排队行为。结果能说明该服务对并发的响应，却没有静态调度对照组。

要单独比较两种调度，需固定其他条件并更换调度方案。本节不据此报告连续批处理相对静态批处理的加速倍数。

### 5.4 输出长度和失败数会改变比较对象

输出 token 总数不同，意味着实际执行的工作量不同。失败请求还可能缩短等待时间。吞吐变化需要连同实际 token 数与失败数一起解释。

固定长度和忽略结束 token 是负载设计。它不代表真实对话的长度分布。结论应写明输入 256、输出 128 的实验条件。

### 5.5 较少请求限制尾部统计的解释

每轮只包含 64 个正式请求，其中 5% 约为三条。P95 的具体值仍按工具的百分位算法计算，但这个数量说明较慢端只涉及少量请求。P95 会受其中少数较慢请求影响。两轮扫描可以观察重复差异，不能据此保证线上尾部延迟。

跨并发组的温度和运行顺序也可能影响结果。遥测用于保留相关证据，不能仅凭温度与延迟同时变化就断定因果关系。

## 6. 延伸

重读分块预填充说明，核对 token 预算与调度的关系。[^chunk] 再按负载模式说明，区分到达速率与客户端并发约束。[^load]

day 06 将使用这四个配置的逐轮结果。先按延迟、失败数和温度门槛筛选，再对候选配置做较长验证。

[^home]: vLLM v0.17.1 官方文档，[首页的性能能力列表](https://docs.vllm.ai/en/v0.17.1/)，包含连续批处理。
[^chunk]: vLLM v0.17.1 官方文档，[Optimization and Tuning，Chunked Prefill](https://docs.vllm.ai/en/v0.17.1/configuration/optimization/#chunked-prefill)。
[^load]: vLLM v0.17.1 官方文档，[Benchmark CLI，Load Pattern Configuration](https://docs.vllm.ai/en/v0.17.1/benchmarking/cli/#load-pattern-configuration)；[bench serve，max-concurrency](https://docs.vllm.ai/en/v0.17.1/cli/bench/serve/#--max-concurrency)。
[^metrics]: vLLM v0.17.1 官方实现，[serve.py，calculate_metrics，L442–L451](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L442-L451)。采用客户端 benchmark 的计时区间，不与服务端 `/metrics` 混用。
[^client-timing]: vLLM v0.17.1 官方实现，[serve.py，并发许可与请求函数调用，L777–L787](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L777-L787)；[endpoint_request_func.py，发送前开始计时，L191–L196](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/lib/endpoint_request_func.py#L191-L196)。
[^throughput]: vLLM v0.17.1 官方实现，[serve.py，calculate_metrics，L563–L569](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L563-L569)。
[^random]: vLLM v0.17.1 官方文档，[bench serve，random dataset options](https://docs.vllm.ai/en/v0.17.1/cli/bench/serve/#random-dataset-options)。
[^warmup]: vLLM v0.17.1 官方实现，[serve.py，预热，L705–L728](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L705-L728)；[正式计时，L789](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L789)。
