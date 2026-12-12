---
title: BAGEL 架构拆解
date: 2025-08-24
description: MoT 双专家、广义因果掩码、CE 与 Rectified Flow 联合训练，以及新模态接入成本差异。
---

# BAGEL 架构拆解

<div class="gz-meta">2025-08-24 · 扩散与多模态</div>

字节 Seed 的 [BAGEL](https://arxiv.org/abs/2505.14683)（*Emerging Properties in Unified Multimodal Pretraining*）把 Qwen2.5-7B 完整复制了一份：原件只处理文本和 ViT token（理解专家），复制件只处理图像 latent token（生成专家）。两套参数在每一层共用同一场 self-attention，文本按交叉熵训练，图像在 FLUX VAE 的 latent 空间按 Rectified Flow 去噪（MSE）。总参数约 14B，每个 token 激活约 7B。

## 三条统一路线的取舍

论文 2.1 节把统一理解与生成分成三类路线：

| 路线 | 做法 | 优点 | 短板 |
| --- | --- | --- | --- |
| 离散自回归 | 同一个 LLM 逐个预测文本和图像码本 token | 复用 LLM 基础设施 | 画质弱于扩散；一张图上千 token，串行生成慢 |
| 外挂扩散 | LLM / VLM 输出少量语义条件 token 给独立扩散模型 | 收敛快、数据需求少 | 中间几十个 token 形成信息瓶颈，长上下文细节易丢失 |
| 一体化 Transformer（BAGEL） | 同一条序列、每层共享自注意力 | 无中间瓶颈，适合大规模交错数据 scaling | 训练算力开销最高 |

BAGEL 要吃大规模网页图文交错和视频帧数据，因此选了第三条路，让语言模型主干直接承担扩散去噪。

## 三个预训练部件与连接层

架构由三个现成预训练模型加少量新层组成：

- **LLM 骨干**：Qwen2.5-7B（3584 维、28 层、GQA 4 个 KV 头），额外加了 QK-Norm 稳定训练。原件做理解专家，28 层可训练主体复制一份做生成专家（embedding 和 `lm_head` 不复制）。
- **理解视觉编码器**：SigLIP2-so400m/14（从 384 分辨率插值位置编码到 980×980，配合 NaViT 支持任意宽高比）。Alignment 阶段冻结，之后放开训练。
- **生成编码/解码器**：FLUX VAE（8 倍下采样、16 通道 latent），全程冻结。
- **新增小层**：ViT 到 3584 维的 MLP connector、`vae2llm`（64→3584）、`llm2vae`（3584→64）、timestep embedder，以及两套 2D 位置编码。

其中 `llm2vae` 初始化为全 0，训练刚起步时预测的速度全为 0，避免生成分支一开始把随机梯度冲进原有 Qwen 权重里。

## 一张图怎么变成 token

以 1024×1024 的图片为例，在 BAGEL 里会走两条路：

- **VAE 路（生成）**：1024×1024×3 过 FLUX VAE 变成 128×128×16，再每 2×2 合成一个 patch，得到 64×64 = 4096 个 token，每个 64 维；经 `vae2llm` 投到 3584 维，加上时间步嵌入和 2D 位置编码，送进生成专家。
- **ViT 路（理解）**：最大 980×980 过 SigLIP2（patch 14）得到最多 70×70 = 4900 个 1152 维特征，经 MLP connector 投到 3584 维并加 2D 位置编码，送进理解专家。

纯文生图只需要 VAE 路，序列排布大致如下：

```text
[bos] 画 一只 戴 墨镜 的 柯基 [eos]  [start_of_image]  z₁ z₂ … z₄₀₉₆  [end_of_image]
└────────── 文本：理解专家 ──────────┘ └─ 文本 ─┘        └─ 加噪 VAE：生成专家 ─┘
```

做图像编辑时，原图会进序列两次：一次走 ViT 路提供语义，一次走 VAE 路且 `timestep = 0`（干净 latent）保留像素细节。

两个结构细节比较省事：第一，整张图的 4096 个 token 在一维 RoPE 上共用同一个位置编号（整张图只让位置加 1），图内空间关系交给额外的 2D 可学习位置嵌入，避免后面的文字被大图撑得太远；第二，时间步 $t$ 不走 DiT / FLUX 常见的每层 AdaLN，只在入口处直接加到 VAE token 的初始隐状态上，主干层保持原版 Qwen 结构。

## MoT：权重分开，注意力共享

源码 `qwen2_navit.py` 里的 `PackedAttentionMoT` 展示了 MoT（Mixture of Transformers）的实现。每层里 Q/K/V/O 投影、QK-Norm、两个 LayerNorm 和 FFN 全有两份，只有把整条序列拼起来算注意力这一步共享：

```python
# qwen2_navit.py · PackedAttentionMoT.forward（节选）
packed_query_states[packed_und_token_indexes] = self.q_proj(packed_sequence_und)
packed_query_states[packed_gen_token_indexes] = self.q_proj_moe_gen(packed_sequence_gen)
# k_proj / v_proj 同理各两份
attn_output = flex_attention(Q, K, V, block_mask)
# o_proj、FFN 也各两份
out[und_idx] = self.mlp(self.post_attention_layernorm(h[und_idx]))
out[gen_idx] = self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(h[gen_idx]))
```

MoT 里没有可学习路由器，token 走哪套权重由模态类型固定决定。总参数量约为原 Qwen2.5-7B（7.6B）加复制的 28 层主体（6.5B）再加 SigLIP2（0.4B），合计约 14.5B；每个 token 只走其中一套，所以激活约 7B。权重分开避免了理解和生成在 FFN 里抢参数，同时生成专家每层都能通过注意力直接读到文本和输入图的 K、V。

## 广义因果注意力

交错序列里既有逐字生成的文本，又有整体去噪的图像，掩码按三条规则构造：

1. 段内：文本用因果掩码，图像 token 内部全双向。
2. 段间：后面的段可以看到前面所有段。
3. 例外：后面的 token 不能看前面图的“加噪 VAE”，只能看它的“干净 VAE”和 ViT。

训练交错样本时，每张图准备三份 token：加噪 VAE（算 MSE 损失）、干净 VAE（给后文当像素条件）和 ViT（给后文当语义条件）。加噪 VAE 只是训练时的去噪题目，推理时上一张图生成完就是干净的，屏蔽它才能对齐训练和推理分布。推理时也只把干净 VAE 和 ViT 写进 KV Cache，并用 PyTorch FlexAttention 实现块稀疏掩码（论文报告比朴素 SDPA 快约 2 倍）。

## 训练目标、推理与涌现曲线

一个前向同时算文本交叉熵和图像的 Rectified Flow 速度场 MSE，损失权重全阶段保持 `CE : MSE = 0.25 : 1`：

```python
# bagel.py · Bagel.forward（节选）
packed_timesteps = self.timestep_shift * t / (1 + (self.timestep_shift - 1) * t)
packed_latent = (1 - t) * packed_latent_clean + t * noise
target = noise - packed_latent_clean
mse = (packed_mse_preds - target[has_mse]) ** 2
ce = F.cross_entropy(self.language_model.lm_head(h[ce_idx]), labels)
```

高分辨率阶段（1024）会把 `timestep_shift` 从 1.0 调到 4.0，因为 4096 个 token 空间冗余高，同样噪声比例下比 256 图容易猜回去，需要往大噪声方向偏移。

推理时，看图说话只走理解专家，和普通 Qwen 推理一致；文生图先把上下文 prefill 进 KV Cache，再初始化 4096×64 噪声从 $t=1$ 到 $0$ 走欧拉采样（README 推荐 50 步），每步去噪不写回 cache。编辑任务支持文本和图像两路 CFG，并配合 CFG-Renorm 防止过饱和，只在噪声较大的前半程（典型 `[0.4, 1.0]`）开启 CFG 省去后半程额外前向。

整个模型经过四阶段约 5.2T token 训练：

| 阶段 | 目的 | 学习率 | 步数 | Token 量 | 生成分辨率 |
| --- | --- | --- | --- | --- | --- |
| Alignment | 只训 MLP connector，对齐 SigLIP2 与 Qwen | 1e-3 | 5K | 49 亿 | — |
| Pre-training | 除 VAE 外全可训，加 QK-Norm | 1e-4 | 200K | 2.5T | 256, 512 |
| Continued Training | 提分辨率，加大交错数据比例 | 1e-4 | 100K | 2.6T | 512, 1024 |
| SFT | 高质量子集精调，EMA 0.995 | 2.5e-5 | 15K | 727 亿 | 512, 1024 |

常数学习率方便加数据继续训而不用重设调度。另外论文构造了约 50 万条“先推理再生成”数据（Qwen2.5-72B 扩写指令 + FLUX.1-dev 出图），用来训练 thinking 模式。

按论文记录，不同能力达到峰值 85% 所需训练量差别很大：常规理解 0.18T 饱和，常规生成 0.68T 饱和，普通编辑需要 2.64T，而需要常识和多步推理的智能编辑直到 3.61T 才跨过拐点（3.5T 之前面对看不懂的编辑指令常直接原样复制输入图）。像医学领域的 UniMedVL 直接在 BAGEL-7B-MoT 上用 560 万样本继续训练，也是因为底层生成与编辑能力靠几百万领域样本从头训不出来。

## 为什么新模态“理解”便宜，“生成”贵

对比 Alignment 阶段的 5K 步和后面几万亿 token，可以看出一个通用规律：给 LLM 接入新模态的理解能力，常见套路是冻住语义编码器 + 小连接层 + 冻住 LLM，只训连接层就能很快对齐。SigLIP2 是图文对比学习训出来的，图像和文字向量本来就在相近的语义空间里，MLP connector 基本只做坐标系变换（1152→3584）；如果换成视觉自监督编码器（DINO / DINOv2）或纯像素重建编码器（MAE），连接层还得补语义映射，代价会依次升高。

生成方向没有这条捷径。噪声 latent 和语言语义原本毫无关系，复制出来的那份 Qwen 必须从零学会在噪声流形上预测去噪速度，只能靠大规模数据和算力硬堆。音频、点云等其他模态也是同样的情况。
