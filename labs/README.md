> 公开课程说明：以下4070 Ti / 64GB / WSL记录来自作者的验证环境，不表示检测访问者设备。请先按[下载与运行指南](../reference/start-here.html)下载完整课程。GPU实测尚未完成。

# 数值实验

## 推荐先做：8组实验工作台

[完整步骤、对照图和观察问题](../reference/experiment-workbench.html) · [作者WSL实际示例报告](results/workshop-demo/workshop-report.html)。只用Python标准库，不下载模型。

```bash
python3 labs/workshop.py all --out labs/results/workshop-mine
python3 labs/workshop.py cache --tokens 13 --out labs/results/cache-t13
python3 labs/workshop.py online --tokens 17 --out labs/results/online-t17
```

8组覆盖layout、cache、online、gqa、rope、quant、moe、scheduler。每组固定输入/权重，再改变一个条件，保留错误实现作为反例。生成HTML图表和逐步追踪、JSON中间值、CSV比较表。`--seed`只改随机输入/权重；`--tokens`改变适用实验的序列长度，范围4–32。layout/scheduler为固定案例；online至少9个位置。

先做cache → online → gqa；接着编辑`labs/workshop_student.py`的mask、GQA组号、tile合并、MoE加权回填。检查器返回具体反例：

```bash
python3 labs/check_workshop.py mask
python3 labs/check_workshop.py all
# 以下检查参考实现与检查器本身；不代表你已完成TODO
python3 labs/check_workshop.py all --reference
python3 labs/check_workshop.py --self-test
```

退出码0=通过，1=实现错误，2=TODO未完成。`workshop_solutions.py`提供独立参考；自己尝试后再查看。保留比较结果时使用不同`--out`，同名报告会被覆盖。

GPU升级入口分开扫prefill/decode、上下文和batch，显式math/flash后端；默认只需小张量，不加载模型：

```bash
python3 labs/gpu_workshop.py --plan
python3 labs/gpu_workshop.py --diagnose
python3 labs/gpu_workshop.py --contexts 128 512 1024 --batches 1 --out labs/results/gpu-context
python3 labs/gpu_workshop.py --contexts 512 --batches 1 2 4 --out labs/results/gpu-batch
```

`--plan`可无torch运行；真正计时需CUDA PyTorch。BF16正确性校验后做warmup、5组CUDA event与host wall计时，报告每调用中位数/范围及allocator峰值增量。unsupported flash为skip，不静默回退。当前尚未实际执行GPU测量。

## 第04课：跟踪一行新KV

配合[KV写入与Attention动态图解](../lessons/0004-attention-slot-mapping.html)，只需Python标准库：

```bash
python3 labs/kernel_lab.py --self-test
python3 labs/kernel_lab.py --mode decode
python3 labs/kernel_lab.py --mode prefill --query 1
python3 labs/kernel_lab.py --mode prefix --query 2
python3 labs/kernel_lab.py --relocate
```

打印本轮输入行、时间位置、物理槽、读回顺序、分数、权重和输出。更换物理块后输出保持不变；写错新V会改变结果。它是数值逻辑模拟，不执行Triton，不测GPU耗时。

## 消耗与瓶颈：解析计数实验

配合 [8步前向账本](../reference/transformer-costs.html) 和33–36课，只需Python标准库：

```bash
python3 labs/cost_lab.py --self-test
python3 labs/cost_lab.py --model toy --tokens 3
python3 labs/cost_lab.py --tokens 4096 --causal
python3 labs/cost_lab.py --mode decode --context 4096 --batch 8
```

先预测长度翻倍、batch增大、GQA改MHA时，FLOPs与KV如何变化，再核对输出。脚本只给解析数量，不测GPU；权重流量代理、元素容量、实际峰值和执行时间是不同量。默认只投影每请求末行logits，`--all-logits`改为本轮所有行。

## 维度转换：逐元素打印与核对

配合 [逐格维度图解](../reference/dimension-walkthrough.html) 运行：

```bash
cd ~/vllm-learn
python3 labs/dimension_lab.py
# 也可：bash labs/run-wsl.sh dimensions
```

只需 Python 标准库。六组实验覆盖 reshape / transpose / 正确与错误合头、QKV 不等宽切片、attention 收缩轴、packed 与 paged 索引、SwiGLU 和普通 Linear 的 TP。先预测某个元素的新坐标，再对照打印；列表实验不冒充 PyTorch 的物理 stride 或 GPU 性能验证。

## Transformer 与框架数值实验

4070 Ti / 64GB / WSL的完整实验入口见 [LOCAL-LABS.md](LOCAL-LABS.md)：包含无依赖调度模拟、逐轮HTML报告以及4组GPU合成实验脚本。GPU脚本需要已有CUDA PyTorch环境；默认WSL解释器本次未发现PyTorch，未宣称GPU结果已验证。

在项目根目录运行，需要 Python 3 与 NumPy；不下载模型、不修改 vendor、不要求 CUDA。

```bash
python labs/transformer_lab.py all
python labs/inference_lab.py all
```

- `attention`：查看 scores / weights / output。
- `rope`：半切布局、范数、共同位置平移的不变量。
- `cache`：两层随机 toy decoder（GQA、Q/K RMSNorm、RoPE、SwiGLU），验证完整前向与逐 token / chunked KV 前向的数值等价；错误 mask 是负对照，必须产生偏差。
- `online`：在线 softmax 的 tile 合并与完整 softmax 对照。
- `packed`：多请求的 positions、query_start_loc、seq_lens、slot_mapping。
- `eplb`：单历史步、单层的副本放置手算例，不是完整 EPLB 实现。
- `spec`：人为 graph 耗时曲线下的 DSpark 预算直觉与 vLLM 回退账本，不是实测。

数学实验以 float64 小随机矩阵隔离算法问题，不能代表 BF16 GPU kernel 的误差范围、模型质量或吞吐。单卡GPU实跑沿原课程07，在既有WSL环境中完成；用 `benchmark-template.csv` 记真实数据，未知指标留空。只有总generate耗时，不能编造TTFT/ITL。

每次练习先预测结果，再运行；隔1、3、7天不看答案重做。自评只保存在页面的浏览器localStorage，学习掌握记录需后续对话中有实际证据后再更新。
# Transformer演进：标准库对照实验（37–40课）

配合[演进图解](../reference/transformer-evolution.html)，在课程根目录的WSL终端运行：

```bash
bash labs/run-wsl.sh evolution
python3 labs/evolution_lab.py --kv-heads 1
python3 labs/evolution_lab.py --gate-width 3072
```

先预测：减少KV头是否也减少QK/AV配对？SwiGLU保持相同中间宽度时是否更省参数？脚本给出解析账本，并验证RoPE共同平移、LN/RMSNorm平移负对照、同一GQA模型的两种等价实现、MLA内容分支线性重排。它只用Python标准库，不下载模型；不验证训练质量，也不产生4070 Ti实测性能。
