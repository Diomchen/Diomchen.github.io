# Transformer 消耗与瓶颈：来源与计数边界

编写于2026-11-30，服务第33–36课与 `reference/transformer-costs.html`。

## 已阅读的主源

- [Attention Is All You Need，v7](https://arxiv.org/html/1706.03762v7)：Figure 1、§3.1–3.5、§4 / Table 1、§5.2。检查三种attention、Post-Norm、ReLU FFN、训练并行与自回归生成；卷积对数路径保留dilation条件。
- [FlashAttention，v2](https://arxiv.org/html/2205.14135v2)：Figure 1、§2、Algorithm 0–1 / §3。检查S/P物化、片上tiling、online softmax与IO复杂度；不把dense算术说成线性。
- [NVIDIA Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)：GEMM工作量、FMA、math/memory bounds。用于基本方法，不引用型号峰值。
- [Google DeepMind Scaling Book / Rooflines](https://jax-ml.github.io/scaling-book/roofline/)：工作量、传输量、算术强度与理想时间下界。采用方法，不移植其TPU/H100利用率到4070 Ti。
- [Convolutional Sequence to Sequence Learning](https://arxiv.org/abs/1705.03122)：摘要；作为补读入口，不引用历史加速比到本课程硬件。
- 现代Qwen结构和尺寸来自课程已有的固定config及源码摘录；三个vendor提交保持原样。

网页通过Python requests实际取得；研究缓存不打包整篇论文。web工具部分调用未返回可用文本，不据此声称未读取来源已经核验。

## 自行推导的量

采用1次FMA=2 FLOPs，GEMM近似2MKN。H为残差宽度，Q=Hq·d、K=Hkv·d、F为FFN宽度，N为本轮新token数。

- QKV：2NH(Q+2K)；O：2NQH；ReLU FFN：4NHF；SwiGLU：6NHF。
- 全方阵attention：4BT²Q；理想causal：4B·T(T+1)/2·Q；decode：4BSQ，S含当前token。
- LM head：2RHVocab，生成默认R=B，全部位置前向R=N。
- 标准KV：2LBSKs；一层一份dense分数张量：BHqT²s。元素容量不是峰值显存。
- Qwen每token每层线性主矩阵31,457,280 FLOPs；28层+一次tied词表共595,984,384个主矩阵参数，BF16为1,191,968,768B。省略小norm参数等，不是精确整模型占用。
- Toy单层B1/T3/H4/F8、ReLU、词表8、末行head，全方阵976 FLOPs；理想causal928。

实际causal kernel可能计算边界tile的额外元素。softmax、norm、RoPE、激活、残差、采样、host、kernel launch、workspace另计；统计量dtype与训练/推理保存项依实现不同。

## 不能据此推出的结论

- FLOPs占比不是时间占比；prefill算力、decode带宽只是有条件的常见现象。
- 容量不是IO；权重一次+KV一次是流式代理，不是backend实测流量。
- max(F/P,bytes/BW)是理想下界。假想100TFLOP/s、500GB/s不代表4070 Ti规格或实测。
- 12GB显存不与64GB主存直接相加；4070 Ti显存为GDDR6X，不是HBM。
- 本轮未测本机GPU性能。标准库与浏览器验证不能证明引擎吞吐加速。

## 图解重做范围

15–32课36张概览SVG按一个问题、具体实例、一条读图线索重画。10张坐标详图保留证明细节，增加先读小例子与展开完整矩阵。原01–14课复用相关图（05已通过TP详图覆盖）。新增8张成本/依赖图，共54张。

浏览器与标准库检查覆盖解析模型、输入验证、causal基线、batch与GQA、移动端、打印和离线静态阅读。具体结果在本地QA目录。
