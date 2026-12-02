# Transformer 从 2017 到课程 Qwen3：结构分支、公式与来源

编写／核验日期：2026-12-03。用途：为新增中文演进模块（第 37–40 课及对照页）提供可核对的事实、图解关系与计数边界。选取 2017–2025 的代表性工作，落点是课程固定的 Qwen3-0.6B；不是截至 2026 的完整模型史，也不声称这些改动是每个现代模型的必选项。

已读仓库 `AGENTS.md`、`docs/teaching-diagrams.md`、既有 `transformer-costs-2026-11-30.md`、固定配置及 nano-vllm 源码。图解继续遵守“一个 query／一个 token／一次状态变化”的粒度；同时保留分支总览。以下“推导”是根据所引公式或本地配置计算，不是论文基准测试。

核验方式：先使用 web 工具搜索／打开主源；部分调用返回空文本，不能据此声称已经阅读。之后用 Python 标准库 `urllib.request` 直接取得 arXiv 摘要页和 HTML 正文、官方仓库及配置；GPT 原始 PDF 用 bundled Python 的 pypdf 在内存中提取。OpenAI 文章直接 HTTP 请求返回 403，发布日期由官方搜索结果核对；原始 GPT 结构由可读取的官方 PDF 核对。本文不依靠二手博客。动态官方网页只用于注明日期或机制，课程实现以固定提交为准。

## 1. 先画分支，不画一根“淘汰旧版”的箭头

2017 原始模型已经包含 attention、逐位置 FFN、残差及归一化；后续选择包括网络家族、归一化位置／算法、FFN、位置方法、KV 表示与条件计算。GPT、BERT、T5 是面向不同训练目标的结构分支；不能画成“GPT → BERT → T5 → 所有现代 LLM”。[S01][S02][S03][S04]

| 时间标签 | 对应工作 | 应该怎样写日期／关系 |
| --- | --- | --- |
| 2017-01-23 | Sparsely-Gated MoE | arXiv v1；早于 Transformer，原论文用于堆叠 LSTM 间，不能说 MoE 在 2021 才出现。[S13] |
| 2017-06-12 | Attention Is All You Need | arXiv v1；encoder–decoder、Post-LN、MHA、ReLU FFN、正弦位置编码。[S01] |
| 2018-06-11 | GPT / Improving Language Understanding by Generative Pre-Training | OpenAI 官方文章日期；原始论文不是用本表的 arXiv 首次提交日期计年。[S02] |
| 2018-10-11 | BERT | arXiv v1；双向 encoder 表征与 MLM，不是 GPT 自回归 decoder 的后继替换。[S03] |
| 2019-10-16 | RMSNorm | arXiv v1；归一化算法轴。[S06] |
| 2019-10-23 | T5 | arXiv v1；JMLR 出版年份为 2020。encoder–decoder，且已经采用子层前的简化归一化。[S04] |
| 2019-11-06 | MQA | arXiv v1；共享 KV，主要针对增量解码的 KV 带宽。[S11] |
| 2020-02-12 | On Layer Normalization in the Transformer Architecture | arXiv v1；分析 Post-LN / Pre-LN，不能说此论文首次发明 Pre-LN。[S05] |
| 2020-02-12 | GLU Variants Improve Transformer | arXiv v1；含 SwiGLU，采用匹配参数量／主矩阵计算量的 FFN 宽度。[S07] |
| 2021-01-11 | Switch Transformers | arXiv v1；top-1 expert 路由的 Transformer MoE。[S14] |
| 2021-04-20 | RoFormer / RoPE | arXiv v1；不能用后续修订／期刊年份抹掉 2021 的首次公开。[S09] |
| 2021-08-27 | ALiBi | arXiv v1；可选位置方法分支，不是 RoPE 的必经下一站。[S10] |
| 2022-05-27 | FlashAttention | arXiv v1；执行算法支线，不是另一个 attention 网络家族。[S20] |
| 2023-02-27 | LLaMA | arXiv v1；§2.2 明确采用 Pre-RMSNorm、SwiGLU、RoPE。[S08] |
| 2023-05-22 | GQA | arXiv v1；介于 MHA 与 MQA 的 KV 共享粒度。[S12] |
| 2023-06-27 | Position Interpolation | arXiv v1；RoPE 长上下文适配的例子，不是把长度配置改大就完成适配。[S24] |
| 2023-09-12 | PagedAttention | arXiv v1；KV 物理内存管理支线。[S21] |
| 2023-12-11 / 2024-01-08 | Mixtral 官方介绍 / Mixtral of Experts 论文 | 前者是可核验的官方文章日期，后者是 arXiv v1；不把报告年份当作模型首次开放年份。[S15][S16] |
| 2024-05-07 | DeepSeek-V2 / MLA | arXiv v1；学习得到的 KV 潜变量及解耦 RoPE。[S17] |
| 2024-12-27 | DeepSeek-V3 Technical Report | arXiv v1；auxiliary-loss-free balancing 与 MTP 是不同机制。[S18] |
| 2025-04-29 / 2025-05-14 | Qwen3 官方发布 / 技术报告 | 前者是官方博客日期，后者是 arXiv v1；本课程的 dense 0.6B 落点。[S25][S26] |
| 2025-09-29 / 2025-12-01 / 2025-12-02 | V3.2-Exp 发布 / V3.2 发布 / V3.2 报告 | 官方 changelog 区分两个发布日；报告 arXiv v1 为 12-02。DSA 作为可选稀疏分支展示。[S19][S30] |

## 2. 原始 2017 基线：先认识一直保留的骨架

- **网络：**encoder 层为 self-attention → FFN；decoder 层为 masked self-attention → 对 encoder 输出的 cross-attention → FFN。每个子层有残差与后置 LayerNorm；decoder 的因果掩码与右移目标共同防止看到待预测 token。[S01 §3.1]
- **Post-LN：**`y = LN(x + Sublayer(x))`。原文 `d_model=512`，base 的 `h=8, d_k=d_v=64`，FFN 内宽 2048；数值只属于该基线。[S01 §3.1–3.3 / Table 3]
- **attention：**`Attention(Q,K,V)=softmax(QKᵀ/√d_k + mask)V`。QKᵀ 沿 head 内通道轴收缩，输出的加权和沿 key-token 轴收缩；K 与 V 的 token 身份必须对齐。[S01 §3.2]
- **FFN：**`FFN(x)=ReLU(xW₁+b₁)W₂+b₂`，每个位置独立应用同一套 FFN 参数；FFN 本身不是另一次跨 token 聚合。[S01 §3.3]
- **位置：**`PE(pos,2i)=sin(pos/10000^(2i/d_model))`，奇数通道用 cos；将 PE 加到 token embedding。原文也比较过 learned position embedding，不能说“Transformer 原理只能用正弦”。[S01 §3.5 / §6.2]

**图题建议：**“一个 token 经过 2017 decoder 层，哪三处会读别的 token？”画出 masked self-attention 和 cross-attention 的来源，FFN 画为本位置内部的通道变换；另外给 encoder–decoder 总览，避免让学习者以为 decoder-only 是 2017 的全部结构。[S01]

## 3. 家族轴：GPT、BERT、T5 选择不同的可见范围与输出任务

| 分支 | 结构与训练信号 | 一张小图应该固定什么 |
| --- | --- | --- |
| GPT，2018 | 原始 GPT 是 12 层 decoder-only、masked self-attention 的语言模型；根据左侧上下文预测下一个 token。原始实现还用了 learned position embeddings 和 GELU，所以不要把“2017正弦+ReLU”原封不动贴到 GPT 上。[S02 §3.1 / §4.1] | 取序列第 3 个位置，只连可见前缀；没有 encoder cross-attention。 |
| BERT，2018 | 多层双向 Transformer encoder；MLM 从双向上下文预测被遮住 token，原始预训练还包含 NSP。双向 attention 的表征用途与逐 token 自回归生成不同。[S03 §3 / §3.1] | `[A, MASK, C]` 中被遮位置同时连 A、C；不要画成按顺序生成 A→B→C。 |
| T5，2019/2020 | encoder–decoder，把任务统一成 text-to-text；原始研究采用 span corruption 等目标。encoder 可读输入，decoder 自回归生成并 cross-attend encoder；§2.1 已将简化 LayerNorm 放在子层输入，并使用相对位置 bias。[S04 §2.1 / §3.3] | 输入和输出用两排 token，分别标“读输入”和“生成输出”，cross-attention 跨两排。 |

上述三分支是并列结构选择。T5 同时说明“保留 encoder–decoder”也可以修改归一化及位置方法；家族选择和子层改动是可组合的轴。[S02][S03][S04]

## 4. 归一化轴：先区分放哪里，再区分怎么算

### 4.1 Post-LN → Pre-LN，改的是残差旁的计算次序

- **之前：**`y = LN(x + F(x))`。
- **之后：**`y = x + F(LN(x))`；一整堆 Pre-LN block 常另有最终 norm，具体看模型。两式不是可随意调换的同一函数。[S05 Figure 1][S08 §2.2][S27]
- **收益：**Xiong 等分析了初始化时 Post-LN 靠近输出的较大梯度、warm-up 的作用及 Pre-LN 的较良好梯度；这是训练稳定性与优化证据，不是“所有 Pre-LN 模型不需要 warm-up”的定理。[S05 abstract / §3–4]
- **边界：**移动 norm 不会改变 attention 的逻辑 token 配对数，也不保证冻结 checkpoint 直接改代码后行为不变；后者由两式即可看出，是本笔记的函数比较推论。[S05]

### 4.2 LayerNorm → RMSNorm，改的是通道归一化算法

对一个长度 `d` 的 token 向量，记 `μ=mean(x)`：

- `LN(x)=γ ⊙ (x−μ)/sqrt(mean((x−μ)²)+ε) + β`。
- `RMSNorm(x)=γ ⊙ x/sqrt(mean(x²)+ε)`，标准形式不减均值；是否有额外 bias 要看具体实现，课程实现无 β。[S06 §2–3][S28]
- RMSNorm 保留重缩放不变性，去掉重居中操作；原论文对多个任务报告更低归一化运行开销，不能把其实验百分比移植为本课程整模型加速比。[S06]
- Pre-LN/Post-LN 是“位置”，LN/RMSNorm 是“算法”，两者不要合并为一个名词。LLaMA §2.2 与课程 Qwen3 是采用 Pre-RMSNorm 的具体例子。[S08][S25][S27][S28]

**图题建议：**“同一根 residual 直通线，norm 移到哪里？”只用 `x=[2,4]` 的一条主干和一个 F 方块；再用另一个分图比较均值减除与 RMS 缩放，避免同时更改两个轴。

## 5. FFN 轴：两矩阵 ReLU → 三矩阵 SwiGLU，要先匹配宽度

用行向量约定、忽略 bias，残差宽度为 `D`，内宽分别为 `F_r / F_g`：

- **之前：**`ReLU(xW_up)W_down`，`D → F_r → D`，主矩阵参数约 `2DF_r`；每 token 主 GEMM FLOPs 约 `4DF_r`。
- **之后：**`[SiLU(xW_gate) ⊙ (xW_up)]W_down`，两条 `D→F_g` 支路相乘，再 `F_g→D`；主矩阵参数约 `3DF_g`，主 GEMM FLOPs 约 `6DF_g`。`SiLU(z)=z·sigmoid(z)`。[S07 §2 / Eq.6][S29]
- **公平比较推导：**若匹配主矩阵参数和乘加工作，`3DF_g=2DF_r`，故 `F_g=(2/3)F_r`。基线若 `F_r=4D`，则 gated 宽度约 `8D/3`。Shazeer 的比较采用这一缩宽；LLaMA §2.2 也明确写 `(2/3)·4D`，实际模型可能为并行或 kernel 对齐而取整。[S07][S08]
- **最小例子：**`D=12, F_r=48, F_g=32`，两者均为 1152 个主矩阵权重；不能在相同 `F=48` 下声称 SwiGLU “免费增加 gate”。以上为代数推导，不包含 bias、激活和 norm 的标量工作。[S07]
- **收益／代价：**GLU Variants 的实验观察到部分门控变体比 ReLU/GELU 更好的质量；gate 是逐通道软乘法，三条投影改变参数／计算配置，并不等于 MoE 的少数 expert 路由。[S07][S13]
- **课程实例边界：**Qwen3-0.6B 的 `D=1024, F_g=3072=3D` 来自真实配置；它不等于理想参数匹配的 `8D/3`。因此不要把实际 Qwen FFN 与 `F_r=4D` 的 ReLU FFN 说成严格等参。[S26][S27]

**图题建议：**“同一个 token 为何从一条上投影变成两条？”图中必须分别画 gate/up 两个 `F_g` 向量、逐元素乘号和一个 down 投影；第二条支路不是另一个 token。

## 6. 位置轴：加到输入 → 旋转 Q/K，也可以选择 attention bias

- **2017 正弦：**位置向量加到输入 embedding，再投影到 Q/K/V。[S01 §3.5]
- **RoPE：**对每个 head 内相邻二维坐标作位置相关旋转，写成 `q̂_m=R_m q_m, k̂_n=R_n k_n`。它满足 `q̂_mᵀk̂_n=q_mᵀR_(n−m)k_n`，使点积显式依赖相对位置；标准课程路径旋转 Q、K，V 不作这一步旋转。[S09 §3.1–3.2 / Eq.8–15][S27]
- **只展示一对坐标：**位置 0 的 `[1,0]` 与位置 1 的 `[1,0]` 使用不同角度；保持 token 颜色表示同一位置，箭头只表示旋转。整个 head 的 RoPE 是多对坐标各有频率，不能画成所有通道共用一个角度。[S09]
- **长度边界：**RoPE 的公式可计算更大位置，不等于模型在任意长度可靠。Position Interpolation 的 §2.2–2.3 讨论直接外推的高 attention score，并用位置缩放及适配训练扩展上下文；配置长度、位置缩放、训练分布和实际任务质量应分别验证。[S24]
- **可选 ALiBi：**在 causal attention score 上加随 query/key 距离变化的线性 penalty，例如 `q_i·k_j/√d − m_h(i−j), j≤i`；它是另一条位置方法支线，不是对 V 做旋转，也不是必须在 RoPE 之后叠加。[S10]

不要说“正弦没有相对位置信息，RoPE 才有”：原始正弦方案也利用固定偏移可表示为线性变换的性质；准确区别是位置进入网络的方式及点积的相对位置形式。[S01 §3.5][S09]

## 7. KV 共享轴：MHA → MQA / GQA，减少 KV 容量不等于减少 query 头

统一计数：`B` 批大小，`L` 层数，`S` 已缓存 token 数（含当前参与 attention 的 token），`Hq` query 头，`Hkv` KV 头，`d` 每头 K/V 维度，`s` 每元素字节。这里 K/V 同维；不同维须分开相加。[S01][S11][S12]

| 方式 | query 头 | KV 头 | query 头怎样取 K/V |
| --- | --- | --- | --- |
| MHA | Hq | Hq | 每个 query 头一组独立 KV |
| MQA | Hq | 1 | 所有 query 头共享一组 KV |
| GQA | Hq | Hkv，通常为 Hq 的因数 | 每组 `g=Hq/Hkv` 个 query 头共享一组 KV；`kv_head=floor(q_head/g)` |

以上是 MQA 与 GQA 论文的结构关系；GQA 也把 MHA/MQA 视为组数不同的端点。[S11][S12]

- **cache 容量推导：**标准 KV 元素数 `2LBSHkv d`，字节再乘 `s`。`Hq=8` 时，`Hkv=8/2/1` 的容量比例是 `8:2:1`，不是 `8:4:1`。[S11][S12]
- **逻辑配对推导：**固定 `Hq`，全 causal prefill 的 query-key 配对仍为 `B·Hq·T(T+1)/2`；单步 decode 是 `B·Hq·S`。每个 query head 都有自己的分数与权重，即使读的是同一组 K/V。QKᵀ 与 AV 的主算术约 `4·配对数·d` FLOPs；GQA 不自动把这部分乘 `Hkv/Hq`。[S01 attention 公式][S11][S12]
- **确实会减少的工作：**K/V 投影输出宽度、cache 存储、读 KV 的带宽需求；实际读取复用和运行速度还依赖 kernel、batch、并行切分及硬件。MQA 的原始动机正是增量生成的 KV 带宽，而 GQA 给质量／效率提供中间选择。[S11 abstract / §2–3][S12 abstract / §2–3]
- **质量边界：**减少 KV 头改变模型参数共享关系；不是运行时删掉若干 head 就保证相同输出。GQA 论文包括从 MHA checkpoint uptraining 的方法，说明模型适配也是问题的一部分。[S12]

**图题建议：**“8 个 query 头，为何只存 2 组 KV？”固定 8 条 query 输出线，先显示每 4 条连到同一组 K/V；旁边只对比 cache 格子数。不要顺手把 query 线也删成 2 条。

## 8. MoE 轴：一个 dense FFN → 路由选择少数 FFN 专家

- **之前：**每 token 经同一个 dense FFN。
- **之后：**`y_t=Σ_(e∈TopK(router(x_t))) g_(t,e)·Expert_e(x_t)`，具体模型还可能有共享专家；token 的专家选择可以随层和位置改变。2017 Sparsely-Gated MoE 已提出稀疏专家组合；Switch 采用每 token 一个专家，Mixtral 8x7B 在每层 8 个 FFN 专家中选 2 个。[S13][S14 §2][S15 §2]
- **参数口径推导：**若共有 E 个同宽专家、每 token 选 k 个，专家相关总参数近似 `E·P_expert`，激活参数近似 `k·P_expert`；还要分别加 shared attention、embedding、router、共享专家等参数，不能把整体参数直接写成 `E×模型名`。[S13][S15]
- **准确例子：**Mixtral 官方文章写 46.7B total / 12.9B per-token；论文摘要四舍五入为 47B / 13B。它不是 56B 总参数，也不能由 12.9B active 推断部署显存等于 12.9B 权重大小。原始 DeepSeek-V3 报告写 671B total / 37B activated；active 是计算路径口径，不是整个模型的显存口径。[S16][S15][S18]
- **收益／代价：**条件计算增加容量而不按相同比例增加每 token 专家计算；但专家权重仍需保存／部署，路由不均衡、token dispatch、跨设备通信及小矩阵效率可能成为代价，不能由 active 参数直接推出延迟。[S13][S14][S18 §2.1.2 / §3.2]

**图题建议：**“一个 token 在 4 个专家中实际经过哪 2 个？”一行 token 只高亮两个 expert，再画加权汇合。另一个 token 可选不同专家；全专家数与激活数用不同计数标注。

## 9. MLA 轴：不只共享 KV 头，而是学习一个联合 KV 潜变量

以下改用列向量，`h_t` 为残差隐藏向量，`c_t^KV∈R^dc` 是学习到的 latent；这不是将任意现成 MHA cache 在运行时无损压缩：[S17 §2.1.2]

```text
c_t^KV = W_DKV h_t
k_t^C  = W_UK c_t^KV        （内容 key，可按 head 分块）
v_t^C  = W_UV c_t^KV
```

- **矩阵吸收的核心等式：**单 head 的内容打分 `qᵀ(W_UK,i c_t) = (W_UK,iᵀ q)ᵀ c_t`；加权 value 输出 `Σ_t a_t(W_UV,i c_t)=W_UV,i(Σ_t a_t c_t)`。把后一个矩阵继续与输出投影组合，可以避免在解码时展开并缓存所有 head 的 K/V。两式是结合律／分配律，不是 softmax 可以随意搬位置。[S17 §2.1.2 / Eq.9–13]
- **RoPE 例外非常关键：**对内容 key 直接插入随位置变化的旋转，会阻碍同一套权重的吸收。V2 使用额外的每头 positional query `q_i^R` 和各头共享的 positional key `k_t^R`；打分包括内容点积与 positional 点积。因此实际 cache 必须保留 `c_t^KV` **以及** `k_t^R`。[S17 §2.1.3 / Eq.14–20]
- **cache 形状：**每 token 每层 `dc+dR` 元素，整批为 `LBS(dc+dR)s` 字节。V2 §3.1.2 给 `dc=512, dR=64, H=128, d_content=128`，所以 MLA 是 `512+64=576` 元素／token／layer；不应漏成 512。[S17]
- **比较基线要写清：**V2 Table 1 的标准 MHA 公式是 `2H d_h`，代入 `H=128,d_h=128` 得 32768 元素；这是该表的同记号公式比较。若画“将 MLA 内容 K128、位置 K64、V128 全部按 128 个头显式展开”的另一张图，则为 `128×(128+64+128)=40960`。两种基线含义不同，不要混用。576 与这两个同尺寸算术例子的比值也不是摘要中“相较 DeepSeek 67B cache 降低 93.3%”的跨模型评测数字。[S17 §2.1.4 / Table 1 / §3.1.2]
- **代价／实现边界：**latent 宽度、投影、吸收方式及 prefill/decode kernel 会改变算术和访存布局；不能由 cache 减小倍数直接推出吞吐倍数，也不能说 MLA 已经将 dense attention 的 token 配对图变稀疏。[S17 §2.1 / §3.2.3]

**图题建议：**“一个历史 token，MLA 必须留下哪两条东西？”画 `h_t → cKV[512]` 和 `h_t → kR[64]` 两条 cache 支路；query 侧画内容分数与位置分数相加。先解释这一行 cache，再按需展开吸收等式。

## 10. DeepSeek-V3：路由平衡与 MTP 分开画

- **路由平衡：**用每专家偏置 `b_e` 调整 top-k 选择，依据批级专家负载动态增减；真正乘到 expert 输出上的 gate 值仍来自原始 affinity，不能把“用于选择的 bias”画成“输出权重”。[S18 §2.1.2 / Eq.16]
- **措辞边界：**报告称 auxiliary-loss-free load balancing，但同时保留小的 complementary sequence-wise auxiliary loss，防止单序列极端失衡。因此只能说“主要通过非辅助损失策略调节专家负载”，不能说“训练目标里完全没有辅助损失”。[S18 §2.1.2 / Eq.17–19]
- **MTP 训练：**增加后续 token 预测深度及训练损失，保持预测之间的因果链；这是训练目标与附加模块，不等于部署时天然一次正确输出多个最终 token。[S18 §2.2 / Eq.21–25]
- **MTP 部署有选择：**报告明确可以丢弃 MTP 模块，由主模型独立运行；也可以将模块用于 speculative decoding，需要 proposal／verification 等部署过程。训练质量增益、额外模块、推测加速是三个需要区分的问题。[S18 §2.2 “MTP in Inference”]

## 11. DSA：可选稀疏 attention 分支，不作为所有模型的终点

已由官方报告核实，适合“延伸阅读”而非本课程 Qwen3 的默认算子。[S19][S25][S26]

- DeepSeek-V3.2 的 DSA 包含 lightning indexer 和细粒度 token selection；indexer 对 query 与先前 token 打分，再选 top-k token 参与主 attention。报告介绍从 V3.1-Terminus 经继续训练得到 V3.2-Exp；稀疏训练示例每 query 选 2048 个 KV token。[S19 §2.1]
- **主 attention 配对推导：**若选取上限固定为 k，主 attention 的每 query key 数从 S 变为 `min(S,k)`；prefill 主 attention 部分可记为 `O(T·k·Hq·d)`，但还要算 indexer、top-k、投影及调度。[S19 Eq.1–2]
- **不能声称整个 DSA 严格线性：**论文 Eq.1 的 indexer 仍给 query 与先前 token 打分，朴素序列总配对仍是二次；只是 indexer 的头数／宽度较小且可用 FP8。稀疏主 attention 的复杂度不能代表整条路径。[S19 §2.1]
- **与 FlashAttention 区别：**DSA 的选择决定哪些历史 token 进入主 attention，改变其连接集合；FlashAttention 的 dense 形式保留完整允许集合，只改变计算／保存方式。不能将两者归到一条“丢弃 token 越来越多”的线上。[S19][S20]
- **日期：**V3.2-Exp 官方发布 2025-09-29；V3.2 发布 2025-12-01；V3.2 报告首次 arXiv 提交 2025-12-02。不要把 Exp 和最终版本写成同一发布日期。[S19][S30]

## 12. 执行支线：FlashAttention、分页、Graph 与量化解决不同问题

| 手段 | 具体改变 | 要保留的语义／数值边界 |
| --- | --- | --- |
| FlashAttention，2022 | tiling、on-chip SRAM、online softmax，减少 HBM 往返和完整 S/P 矩阵物化。[S20 §2–3] | dense 版本计算 exact attention，不把 dense query-key 算术改成线性；浮点次序仍可能导致数值差异。论文另讨论 block-sparse 扩展，不能把其稀疏性归给所有 FlashAttention。[S20] |
| PagedAttention，2023 | 逻辑 token-block 经 block table 映射到分散物理 KV 块，改善碎片与共享。[S21 §3–4] | 分页本身不减少逻辑上下文、不减少 KV 维度，也不等于 sparse attention；逻辑相同的 K/V 应指向正确 token。[S21] |
| CUDA Graph | 将工作流实例化后反复 launch，摊薄重复提交开销。[S22 §4.2] | 不是减少模型层数／token 对数的算法；图捕获、形状及参数约束依实现。课程 nano capture/replay 是具体例子。[S22][S31] |
| 量化，例如 GPTQ，2022 | 用低 bit 表示／近似权重，并配合对应计算或解量化；GPTQ 是后训练权重量化例子。[S23] | 属于表示精度／数值实现轴，通常有量化误差，不能与 exact FlashAttention 一起概括成“数学输出完全一样”。权重、activation、KV 量化要分别注明。[S23] |

“执行支线”只表示教学分类，不表示量化无误差、各优化可以无条件叠加或对每种模型都有效。任何加速倍数应说明具体模型、序列长度、batch、dtype、kernel 与设备；本文没有本机 GPU 性能测量。[S20][S21][S22][S23]

## 13. 课程终点：固定 Qwen3-0.6B 的一层究竟是什么

官方技术报告列出 Qwen3 dense 的 GQA、SwiGLU、RoPE、Pre-RMSNorm；移除 QKV bias 并采用 QK-Norm 以稳定训练。这里是“Qwen3 采用该机制”的证据，不是“Qwen3 发明 QK-Norm”的证据。[S25 §2]

本地 `docs/research/qwen3-0.6b-config.json` 与官方模型 revision `c1899de289a04d12100db370d81485cdf75e47ca` 的 config 做 JSON 解析后完全一致；实现以 nano-vllm `bb823b3e06983d71485a8e1f23715ebd87d98ef8` 为准。[S26][S27]

| 位置 | 固定形状／路径 | 讲解边界 |
| --- | --- | --- |
| 残差主干 | `D=1024, L=28`；每 attention/MLP 前 RMSNorm，模型最终另有 RMSNorm | nano 代码把 residual 的加法与 norm 融合，不能因源码返回 residual 两元组而误画成多一条网络。[S26][S27][S28] |
| Q/K/V 投影 | `Hq=16, Hkv=8, d=128`；Q 宽 2048，K/V 各宽 1024；合并 QKV 输出宽 4096 | **不能强行假设 `Hq·d=D`**。此处 Q 宽是残差宽的两倍。[S26][S27] |
| head 内 QK-Norm | Q 为 `[N,16,128]`，K 为 `[N,8,128]`；分别按末轴 RMSNorm | QK-Norm 与主干 `[N,1024]` 的 RMSNorm 是不同位置；V 不做此处 norm。[S27] |
| RoPE 与 attention | QK-Norm 后对 Q/K 作 RoPE；V 直接进入 attention；每两个 query 头共享一组 KV | head 内 learned γ、ε 和后续 RoPE 意味着不能把整个 score 简称为“精确 cosine similarity”。[S27][S28] |
| 输出投影 | attention 输出 `[N,16,128]→[N,2048]→[N,1024]` | 不应把 flatten 后宽度误画成 1024。[S27] |
| SwiGLU | `F=3072`；gate/up 合并投影 `[N,6144]`，切成两个 `[N,3072]`，SiLU 后逐元素乘，再 down 至 `[N,1024]` | gate/up 是同一 token 的两路通道，不是两个 token 的混合。[S26][S27][S29] |
| 位置配置 | `rope_theta=1000000, rope_scaling=null, max_position_embeddings=40960` | 此处只陈述课程固定配置，不由它单独推出任意输入任务的有效上下文质量。[S26][S24] |
| KV 容量推导 | 一 token 一层 `2×8×128=2048` 元素，BF16 为 4096B；28 层为 114688B=112KiB/token；B=1、S=4096 时 448MiB | 仅有效 KV 元素容量，不含分页余量、元数据、权重、workspace、临时张量与分布式复制。[S26][S27] |

QK-Norm 的可解释收益是控制 Q/K 的尺度与训练稳定性；它不是减少 token 配对或 cache 元素数的方法，也不在本文承诺推理加速。Qwen 技术报告的明确目的为 stable training。[S25][S27]

## 14. 常见误讲与可直接采用的修正

| 容易误讲 | 建议课程用语 | 主源 |
| --- | --- | --- |
| Transformer 2017 就是 decoder-only | 原始模型是 encoder–decoder；decoder-only 是分支选择。 | [S01][S02] |
| GPT → BERT → T5 是逐代替换 | 三者采用不同可见范围、目标及输入输出结构。 | [S02][S03][S04] |
| 2020 发明 Pre-LN，所有模型从此不用 warm-up | 2020 论文分析已有 Pre-LN 的初始化／优化；实际训练配方另行决定。 | [S05] |
| RMSNorm 是把 LayerNorm 放到前面 | RMSNorm 是算法，Pre-LN 是位置。 | [S05][S06] |
| SwiGLU 只是把 ReLU 字符串换成 SiLU | 多出 gate/up 两路投影和逐元素乘；公平比较须调整内宽。 | [S07][S08] |
| RoPE 把 Q/K/V 全旋转，所以可以无限长 | 本课程 Q/K 旋转、V 不旋转；有效长度需要适配与评测。 | [S09][S24][S27] |
| GQA 把 attention 计算头数也降成 Hkv | Hq 个 query head 都计算分数与输出；KV 份数减少。 | [S11][S12] |
| FlashAttention 不需要算 T² 个相关性 | dense 版本仍保留允许的 query-key 配对；主要改变 IO 和物化。 | [S20] |
| 分页让模型只看一个 block | 物理分块不删逻辑历史；block table 找回全部允许 KV。 | [S21] |
| 8×7B 就是 56B、激活 2×7B | Mixtral 的 attention 等参数共享；官方给 46.7B total / 12.9B active。 | [S15][S16] |
| MLA 只存 512，等于对任意 cache 做无损压缩 | V2 学习 latent 并另存 64 维 positional key；是架构参数化。 | [S17] |
| auxiliary-loss-free 表示完全没有辅助 loss | V3 仍有 complementary sequence-wise auxiliary loss。 | [S18] |
| MTP 训练使部署直接接受多个 token | 可以丢弃模块；用于推测解码时还需验证。 | [S18] |
| DSA／MoE 都是“稀疏”，所以同一个东西 | DSA 选择历史 token 连接；MoE 选择 FFN 专家，稀疏发生在不同轴。 | [S13][S19] |
| 现代模型都应该加齐所有机制 | 这些是目标、质量、训练和系统约束下的分支；Qwen3-0.6B 本身仍是 dense FFN，没有 MLA/MoE/DSA。 | [S25][S26][S27] |

## 15. 主源目录与证据位置

引用中的日期优先指 arXiv 摘要页 **Submission history 的 v1**；正文可能读取后续版本以获得完整公式和勘误。模型／博客发布日期另写，不偷换为论文首发日。

- **[S01]** Vaswani et al., *Attention Is All You Need*。v1 2017-06-12。正文 [v7 HTML](https://arxiv.org/html/1706.03762v7)，Figure 1、§3.1–3.5、Table 3；原始公式和基线配置。
- **[S02]** Radford et al., *Improving Language Understanding by Generative Pre-Training*。[官方 PDF](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)，§3.1、§4.1；官方文章 [Improving language understanding with unsupervised learning](https://openai.com/index/language-unsupervised/)，2018-06-11。PDF 可读，文章直接请求 403，日期由官方搜索结果核对。
- **[S03]** Devlin et al., *BERT*。v1 2018-10-11；§3、§3.1，encoder、MLM、NSP 与双向上下文。
- **[S04]** Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*。v1 2019-10-23；[正文](https://arxiv.org/html/1910.10683v4) §2.1、§3.2–3.3；架构、Pre-Norm、relative bias、text-to-text 与目标比较。JMLR 2020 是出版口径。
- **[S05]** Xiong et al., *On Layer Normalization in the Transformer Architecture*。v1 2020-02-12；Figure 1、§3–4、abstract；作者明确将 Pre-LN 描述为 recently proposed，而非本论文首次提出。
- **[S06]** Zhang & Sennrich, *Root Mean Square Layer Normalization*。v1 2019-10-16；§2–3，RMSNorm 公式与不减均值。
- **[S07]** Shazeer, *GLU Variants Improve Transformer*。v1 2020-02-12；[正文](https://arxiv.org/html/2002.05202v1) §2 / Eq.5–6；三矩阵及 `2/3` 内宽的匹配比较。
- **[S08]** Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*。v1 2023-02-27；[正文](https://arxiv.org/html/2302.13971v1) §2.2，Pre-RMSNorm、SwiGLU、RoPE 的采用及内宽。
- **[S09]** Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*。v1 2021-04-20；[正文](https://arxiv.org/html/2104.09864v5) §3.1–3.2 / Eq.8–15，Q/K 旋转与相对位置点积；修订／出版年份不改变 v1 日期。
- **[S10]** Press et al., *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*。v1 2021-08-27；方法部分，attention score 的线性距离 penalty。
- **[S11]** Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*。v1 2019-11-06；§2–3 / abstract，共享 KV 与 incremental decoding 带宽。
- **[S12]** Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*。v1 2023-05-22；§2–3，group 数、uptraining 与质量／速度权衡。
- **[S13]** Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*。v1 2017-01-23；§2–3 / abstract，gating、专家、条件计算；原始网络不是 Transformer。
- **[S14]** Fedus et al., *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*。v1 2021-01-11；§2，top-1 路由与容量／负载问题。
- **[S15]** Jiang et al., *Mixtral of Experts*。v1 2024-01-08；§2 / abstract，8 个 FFN 专家、每 token 选 2、总／激活参数。
- **[S16]** Mistral AI, *Mixtral of experts*，官方文章日期 2023-12-11；“Architecture”及参数段落，46.7B / 12.9B。只采用结构与参数，不移植营销式同速断言为本课程测量结论。
- **[S17]** DeepSeek-AI, *DeepSeek-V2*。v1 2024-05-07；[正文](https://arxiv.org/html/2405.04434v5) §2.1.1–2.1.4 / Eq.9–20 / Table 1，§3.1.2；latent、解耦位置、cache 与 512/64 维度。
- **[S18]** DeepSeek-AI, *DeepSeek-V3 Technical Report*。v1 2024-12-27；[正文](https://arxiv.org/html/2412.19437v2) §2.1.2 / Eq.16–19、§2.2 / Eq.21–25 / “MTP in Inference”；偏置路由、补充序列损失、MTP。
- **[S19]** DeepSeek-AI, *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*。v1 2025-12-02；[正文](https://arxiv.org/html/2512.02556v1) §2.1 / Eq.1–2；indexer、top-k、2048、继续训练。另有 [官方 V3.2-Exp 仓库](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)，README 明确 experimental sparse branch，非所有模型共同终点。
- **[S20]** Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*。v1 2022-05-27；[正文](https://arxiv.org/html/2205.14135v2) §2–3 / Algorithm 1，exact attention、tiling、IO；单独区分 sparse 扩展。
- **[S21]** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*。v1 2023-09-12；§3–4，逻辑／物理块、块表、共享与碎片。
- **[S22]** NVIDIA, *CUDA Programming Guide*，2026-12-03 读取 §4.2 “CUDA Graphs”，尤其 overview / Graph Structure；实例化与重复 launch。此为文档核验日期，不宣称 CUDA Graph 首次发明年份。
- **[S23]** Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*。v1 2022-10-31；abstract / §3，后训练权重量化及误差目标。本文不把 GPTQ 等同于全部 activation／KV 量化。
- **[S24]** Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation*。v1 2023-06-27；[正文](https://arxiv.org/html/2306.15595v2) §2.2–2.3，RoPE 直接外推问题和位置插值适配。
- **[S25]** Qwen Team, *Qwen3 Technical Report*。v1 2025-05-14；[正文](https://arxiv.org/html/2505.09388v1) §2 / Table 1，dense 架构及 QK-Norm 目的。报告引用 QK-Norm 先前工作，不能据此写成 Qwen 首创。
- **[S26]** Qwen3-0.6B [官方固定 config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json)；2026-12-03 核验本地 JSON 等值。模型发布日来自 [官方 Qwen3 博客](https://qwenlm.github.io/blog/qwen3/)（2025-04-29）。
- **[S27]** nano-vllm 固定源码 `nanovllm/models/qwen3.py`，commit `bb823b3e06983d71485a8e1f23715ebd87d98ef8`；[attention L14–91](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py#L14-L91)、[MLP L91–122](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py#L91-L122)、[decoder L120–169](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py#L120-L169)。已读取本地 vendor 对应实现。
- **[S28]** 同一 nano-vllm 固定提交 `nanovllm/layers/layernorm.py` L5–50；RMSNorm、residual 融合及 learned weight。读取本地实现。
- **[S29]** 同一 nano-vllm 固定提交 `nanovllm/layers/activation.py` L6–11；`SiluAndMul`。读取本地实现。
- **[S30]** DeepSeek [官方 API changelog](https://api-docs.deepseek.com/updates/)；`Date: 2025-09-29`、`Date: 2025-12-01` 两个发布记录；也可分别直达 [Exp 公告](https://api-docs.deepseek.com/news/news250929/) 与 [V3.2 公告](https://api-docs.deepseek.com/news/news251201/)。
- **[S31]** 同一 nano-vllm 固定提交 `nanovllm/engine/model_runner.py` L196–257；run_model 的 replay 与 capture_cudagraph，课程已有 source-manifest 链接。

[S01]: https://arxiv.org/abs/1706.03762
[S02]: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
[S03]: https://arxiv.org/abs/1810.04805
[S04]: https://arxiv.org/abs/1910.10683
[S05]: https://arxiv.org/abs/2002.04745
[S06]: https://arxiv.org/abs/1910.07467
[S07]: https://arxiv.org/abs/2002.05202
[S08]: https://arxiv.org/abs/2302.13971
[S09]: https://arxiv.org/abs/2104.09864
[S10]: https://arxiv.org/abs/2108.12409
[S11]: https://arxiv.org/abs/1911.02150
[S12]: https://arxiv.org/abs/2305.13245
[S13]: https://arxiv.org/abs/1701.06538
[S14]: https://arxiv.org/abs/2101.03961
[S15]: https://arxiv.org/abs/2401.04088
[S16]: https://mistral.ai/news/mixtral-of-experts
[S17]: https://arxiv.org/abs/2405.04434
[S18]: https://arxiv.org/abs/2412.19437
[S19]: https://arxiv.org/abs/2512.02556
[S20]: https://arxiv.org/abs/2205.14135
[S21]: https://arxiv.org/abs/2309.06180
[S22]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
[S23]: https://arxiv.org/abs/2210.17323
[S24]: https://arxiv.org/abs/2306.15595
[S25]: https://arxiv.org/abs/2505.09388
[S26]: https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json
[S27]: https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py
[S28]: https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/layernorm.py#L5-L50
[S29]: https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/activation.py#L6-L11
[S30]: https://api-docs.deepseek.com/updates/
[S31]: https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L196-L257
