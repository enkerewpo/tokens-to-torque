# Day 06 · 选择一个可用工作点

> **Phase** 1 · serving
> **日期** 2026-12-08 · **机器** DGX Spark · [Spark] · **耗时** 验证约 21 min

按预先设定的延迟门槛，从 day 04 的四个配置中选择候选，再做两轮较长验证。本次选择客户端并发 4。两轮输出吞吐约 52.2 token/s，P95 TTFT 低于 322 ms，P95 TPOT 低于 75.3 ms，整段最高采样温度为 74 °C。

你会做这几件事：

- 将“可用”写成明确的吞吐、延迟和失败条件
- 用两轮扫描结果筛选配置，保留未通过的点
- 为候选配置计算约十分钟的请求预算
- 验证两轮性能，并保留整段温度曲线

产出是一页条件明确的结论、一张温度曲线，以及选择和验证脚本。

## 1. 为什么要学这个

day 04 的最高吞吐出现在并发 64，但其首 token 延迟也更高。只按吞吐排序，还不能决定交互服务采用哪个配置。

day 05 量出了固定配置的重复波动。本节把延迟门槛和温度记录加入选择过程，再检查较长请求集合下的结果。

## 2. 背景

### 2.1 工作点包含哪些条件

**工作点**（operating point）指一组明确的运行条件及其测量结果。这里包括模型、软件版本、服务参数、请求长度、客户端并发和负载生成方式。改变其中一项，需要重新检查结果。

本次使用 day 04 的同一服务。客户端与服务都在 DGX Spark 上运行，HTTP 使用 `localhost`。请求采用原始补全接口，输入 256、输出 128 个 token。不附加聊天模板，不处理图像或视频。

服务仍允许最多 64 条调度序列。候选中的“并发 4”限制客户端未完成请求数，没有把服务端的 `max_num_seqs` 改成 4。

### 2.2 先规定通过条件

服务等级目标（service level objective，SLO）是预先约定的服务指标要求。本节使用以下示例门槛，筛选时要求同一配置的两轮均通过。

| 指标 | 门槛 |
|---|---|
| 失败请求数 | 0 |
| P95 TTFT | 不超过 1000 ms |
| P95 TPOT | 不超过 80 ms |
| 最高采样温度 | 低于 85 °C |

这些值是本次交互负载的选择条件。85 °C 不是设备热保护点。这里没有修改温度或功耗限制。

筛选通过后，比较各配置两轮输出吞吐的均值，选择其中最高者。这个规则只在四个已测配置中选择，不搜索全部服务参数。

### 2.3 较长验证的请求预算

候选确定后，保持输入输出长度和并发不变。增加请求数，使每轮正式计时预计接近 600 s。

设扫描得到的输出吞吐均值为 $\bar q$，单位为 token/s。客户端并发为 $C$。每条请求输出 128 个 token，请求预算定义为：

$$
M=\max\left(64,\ C\left\lceil\frac{600\bar q}{128C}\right\rceil\right).
$$

$600\bar q/128$ 是按扫描吞吐估算的请求数。向上取整到 $C$ 的整数倍，最后一轮也有完整的请求数量。至少保留 64 条请求。实际运行仍有开始和结束阶段，不能把预计时长当作实测值。

本次 $C=4$，计算得到每轮 248 条正式请求。两轮使用同一请求数和种子，另各执行四条预热请求。

### 2.4 闭环结果的解释范围

客户端使用闭环负载（closed-loop load）：每完成一条，再补发一条，直到请求集合耗尽。计时从获得客户端并发许可后开始，包含服务端等待，不包含等待客户端许可的时间。相关计时边界见 day 04。[^load]

因此，本节结果对应至多四条未完成请求的本机测试。独立到达的线上请求可能在入口排队，不能据此推导它们的延迟。

约二十分钟的温度记录也只覆盖这段运行。它不构成长时间热稳定性或其他环境温度下的保证。

## 3. 动手

### 3.1 保持已测服务配置

继续使用 day 04、day 05 的同一常驻服务。模型为 Qwen3.5-9B bf16，revision 为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。

实际 vLLM 为 `0.17.1+a03ca76a.nv26.03.46967107`，NGC 镜像为 `26.03-py3`。PyTorch 为 `2.11.0a0+a6c236b9fd.nv26.03.46836102`，Transformers 为 `4.57.5`，容器 CUDA 为 `13.2`。

服务参数保持 `max_model_len=8192`、`gpu_memory_utilization=0.35`、`max_num_seqs=64`、`max_num_batched_tokens=2048`、seed 42。采用 eager，关闭前缀缓存，限制为文本输入。

客户端仍使用 seed 42、长度范围比例 0、`ignore EOS` 和四条预热。采样参数沿用已记录版本的默认配置，不要求生成文本逐 token 相同。正式计时在预热完成后开始。[^warmup]

### 3.2 从扫描 CSV 中选择

以下命令从仓库根目录执行，沿用前两节的 `RUN_ROOT` 与 `NAME`。先检查选择脚本给出的并发和请求预算。

```bash
python3 days/day06_operating-point/code/select.py \
  days/day04_continuous-batching/results/results.csv
python3 days/day06_operating-point/code/select.py \
  days/day04_continuous-batching/results/results.csv --validation-prompts
```

本次输出分别为 4 和 248。脚本逐轮检查门槛，再比较通过配置的平均吞吐。没有通过的配置时会退出，不自动放宽门槛。

扫描结果中的筛选依据如下。延迟列取两轮 P95 中较大的一个，温度列取该配置整段遥测的最高值。

| 客户端并发 | 平均吞吐 token/s | P95 TTFT ms | P95 TPOT ms | 最高温度 °C | 通过 |
|---|---|---|---|---|---|
| 1 | 12.816 | 131.70 | 77.72 | 72 | 是 |
| 4 | 52.167 | 321.31 | 75.10 | 74 | 是 |
| 16 | 165.997 | 9140.62 | 148.05 | 76 | 否 |
| 64 | 411.188 | 4841.90 | 147.33 | 76 | 否 |

这些数来自 [day 04 的逐轮 CSV](https://github.com/enkerewpo/tokens-to-torque/blob/main/days/day04_continuous-batching/results/results.csv)。并发 4 在通过的两点中具有更高吞吐。

### 3.3 运行两轮验证

验证脚本读取同一份扫描 CSV，重新计算并发与请求预算。

```bash
bash days/day06_operating-point/code/validate.sh
```

本次原始记录写入 `$RUN_ROOT/day06-c4/`。每轮命令、起止时间、客户端结果和服务端计数均保留。温度采样从客户端启动前开始，覆盖预热和两轮正式测量。

### 3.4 导出并绘图

导出器核对两轮完成状态、失败数、实际 token 长度和服务端计数增量。

```bash
python3 common/serving_results.py \
  --run-root "$RUN_ROOT" --tag day06-c4 --repeats 2 \
  --output days/day06_operating-point/results/results.csv \
  --temperature-output days/day06_operating-point/results/temperature.csv
```

性能与温度分别写入清理后的 CSV。温度文件只含相对时间、温度、利用率和功率。

在已有 Matplotlib 的 Python 环境中生成温度图。

```bash
python scripts/plot_week1.py --day 06
```

图像写入 `results/temperature.png`。横轴使用实际采样时间，不按行号假设严格的一秒间隔。

### 3.5 保存日志并停止服务

所有测量与导出结束后，停止本教程启动的容器。`NAME` 沿用 day 04 的值。先核对容器名称、镜像和启动命令，再发送 TERM。

```bash
docker inspect "$NAME" --format '{{.Name}} {{.Config.Image}} {{json .Args}}'
docker kill --signal=TERM "$NAME"
for ((i=0; i<120; i++)); do
  [ "$(docker inspect "$NAME" --format '{{.State.Running}}')" != true ] && break
  sleep 1
done
if [ "$(docker inspect "$NAME" --format '{{.State.Running}}')" = true ]; then
  echo 'Graceful stop timed out; inspect the service before continuing.' >&2
  exit 1
fi
docker logs --timestamps "$NAME" > "$RUN_ROOT/server/final-server.log" 2>&1
docker rm "$NAME"
```

停止等待上限为 120 s。超时则保留容器供检查，不强制终止 GPU 进程。日志、模型权重和镜像继续保留。本次已验证服务正常启动、完成请求并按此流程停止。

## 4. 结果

[Spark] DGX Spark，Qwen3.5-9B bf16，NGC `26.03-py3`，vLLM `0.17.1+a03ca76a.nv26.03.46967107`。候选工作点为客户端并发 4，服务参数与 §3 相同。

[两轮验证数值](results/results.csv)如下。每轮 248 条正式请求全部成功，输入输出长度均为 256/128。延迟列为各轮 P95。

| 轮次 | 计时 s | 输出吞吐 token/s | TTFT ms | TPOT ms | 端到端 s | 失败数 |
|---|---|---|---|---|---|---|
| 1 | 608.527 | 52.165 | 321.944 | 75.051 | 9.827 | 0 |
| 2 | 607.436 | 52.259 | 307.754 | 75.254 | 9.807 | 0 |

两轮均满足预设延迟门槛。整段客户端命令跨度为 20 min 44 s，包含启动与预热。[温度采样](results/temperature.csv)共 1187 条，范围为 61 到 74 °C。

![两轮较长验证期间的 GPU 温度](results/temperature.png)

这组条件下，并发 4 提供约 52.2 token/s 的输出吞吐。P95 TTFT 低于 322 ms，P95 TPOT 低于 75.3 ms，最高采样温度为 74 °C。结论限于本机闭环负载、指定版本和这段观测时间。

## 5. 踩坑

### 最高吞吐点未通过延迟门槛

并发 64 的吞吐更高，但两轮 P95 TTFT 与 TPOT 均超过本节门槛。选工作点需要保留拒绝原因，不能只截取吞吐一列。

### 吞吐 CV 不能代替工作点验证

day 05 的低 CV 来自 64 条请求的三轮实验。本节扩大请求集合，再单独核对尾部延迟和温度。两次实验的请求数不同，各自保留结果。

### 温度峰值的统计范围

CSV 中的最高温度覆盖整个 tag，包括预热和两轮测量。它不是每轮独立温度样本，也不是设备临界温度。

### 保留入口约束

并发 4 是客户端负载约束。线上入口如果继续接收更多请求，等待可能发生在客户端之外。本节没有测量这种开环排队。

## 6. 延伸

用负载模式文档核对并发上限与到达速率的区别。[^load] 更换请求长度或开放到达流时，应另建实验记录。

下一步比较量化方案时，保留本节模型、版本、长度、并发和采样设置。只有这些条件一致，吞吐与延迟差异才有明确的比较对象。

[^load]: vLLM v0.17.1，[Benchmark CLI，Load Pattern Configuration](https://docs.vllm.ai/en/v0.17.1/benchmarking/cli/#load-pattern-configuration)，到达速率与客户端并发约束。客户端计时的具体位置见 day 04 的固定版本源码链接。
[^warmup]: vLLM v0.17.1，[bench serve 的 num-warmups](https://docs.vllm.ai/en/v0.17.1/cli/bench/serve/#--num-warmups)，以及[预热与正式计时实现](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/benchmarks/serve.py#L705-L789)。
