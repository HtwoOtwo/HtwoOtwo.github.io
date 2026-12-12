---
title: From Image to Pixels 论文阅读：双编码器与 <SEG> 条件分割
date: 2026-05-22
description: 拆解 TPAMI 2026 论文 MedPLIB 的双视觉编码器架构、<SEG> 上下文隐状态与 T-projector 接口，以及 Stage III grounding 的梯度回传路径。
---

# From Image to Pixels 论文阅读：双编码器与 `<SEG>` 条件分割

<div class="gz-meta">2026-05-22 · 论文阅读</div>

*论文：From Image to Pixels: Towards Fine-Grained Medical Vision-Language Models（Lingdong Shen et al., IEEE TPAMI 2026）*

多数医学多模态大模型停留在整图问答和文本报告，给不出像素级定位和掩码。这篇论文提出 MeCoVQA 数据集和 **MedPLIB** 框架，想在同一个对话接口里同时支持全图 VQA、区域问答和像素级分割。

仔细看 §IV 的模型结构会发现，MedPLIB 并不是让语言模型自己直接预测像素，而是用两套视觉编码器把语义理解和像素分割拼在了一起：CLIP 负责给 LLM 看懂语义，LLM 吐出 `<SEG>` 位置的上下文隐状态，再经 T-projector 转换成 SAM-Med2D Mask Decoder 的条件向量，由独立的像素支路出掩码。

## 两条视觉通路

整张图在 MedPLIB 里会被编码两次：

```text
                       ┌→ CLIP-L/336 → Vision Projector ─┐
图像 I ────────────────┤                                 ├→ LLaMA-7B / MoE → 文本
                       │                  文本 Embedding ┘         │
                       │                                          ↓ <SEG>
                       └→ SAM-Med2D Pixel Encoder → Mask Decoder ← T-projector(hSEG)
```

1. **VLM 语义通路**：图像进 CLIP-L/336，经 Vision Projector 映射成视觉 token，和文本（以及可选的点/框区域提示，做法是从 CLIP 特征里采样对应区域再过 MLP 放进 `<region>` 标签间）直接拼在一起，进 LLM 做普通的因果自注意力，没有额外加 cross-attention。
2. **像素分割通路**：同一张图另走一遍 SAM-Med2D Pixel Encoder，得到稠密像素特征 $V_p$。$V_p$ 不进入 LLM，直接留给 SAM-Med2D Mask Decoder。

一张图过两遍视觉编码器增加了计算量，这么做的现实原因是直接复用预训练好的 SAM-Med2D Mask Decoder——它预期吃的是自己配套 Pixel Encoder 的稠密特征，不能直接接未经重适配的 CLIP 特征。所以 MedPLIB 的统一更多体现在任务接口和联合训练上，视觉表征本身还是分开的。

## `<SEG>` 和 T-projector 到底怎么接

`<SEG>` 是加进词表的一个特殊控制 token，训练对话长这样：

```text
USER: <image> Please segment the liver in this CT image.
ASSISTANT: The requested region is <SEG>.
```

`<SEG>` 字面本身不含任何坐标或轮廓信息。T-projector 读取的也不是 `<SEG>` 的 token ID、词嵌入或者 `lm_head` logits，而是 LLM 最后一层在 `<SEG>` 位置上的上下文隐状态：

$$
h_{\text{SEG}} = H_{\text{last}}[\text{SEG position}]
$$

经过整串因果自注意力后，这个向量已经把前面的图像 token、用户问题和回答前缀全揉了进去。哪怕所有分割任务输出的都是同一个 `<SEG>` 字符，不同指令对应的隐状态完全不同（$h_{\text{SEG}}^{\text{liver}} \neq h_{\text{SEG}}^{\text{kidney}}$）。接着过 T-projector 映射成 SAM 的条件嵌入，喂给 Mask Decoder：

$$
e_{\text{SEG}} = \text{TProjector}(h_{\text{SEG}}), \qquad \hat{M} = \text{MaskDecoder}(V_p, e_{\text{SEG}})
$$

从分工上看，VLM 在这里充当语义条件生成器，SAM-Med2D 是条件驱动的像素分割器。结构上解耦，但训练时梯度是打通的。

## 三阶段训练与 Stage III 梯度路径

前两阶段走的是常见的 VLM 路线：Stage I 用 LLaVA-Med 数据只训 Vision Projector 做图文对齐；Stage II 用医学问答和区域问答微调除 Vision Tower 外的模块，得到视觉语言专家 $E_{\text{vl}}$。

真正把分割接起来的是 **Stage III（Grounding）**。它从 Stage II 初始化，用约 10 万条 MeCoVQA-G 数据（图像 + 指令 + 含 `<SEG>` 的目标回答 + 二值真值掩码 $M^*$），重点更新 LLM 中的 grounding FFN / expert、T-projector 和 SAM-Med2D Mask Decoder，损失由三部分组成：

$$
L = \lambda_{\text{reg}} L_{\text{reg}} + \lambda_{\text{bce}} L_{\text{bce}} + \lambda_{\text{dice}} L_{\text{dice}}
$$

- **文本自回归交叉熵 $L_{\text{reg}}$**（注意不是正则项）：教模型判断哪些问题需要分割、该在回答什么位置输出 `<SEG>`。如果只给 mask 损失、训练时靠 teacher forcing 硬塞 `<SEG>`，推理时模型不一定自己吐出 `<SEG>`。
- **逐像素二元交叉熵 $L_{\text{bce}}$**：对每个像素做前景/背景二分类。但医学目标往往只占画面极小一块，单独用 BCE 容易被大量背景像素淹没。
- **Dice Loss $L_{\text{dice}}$**：直接优化预测概率图 $P = \sigma(Z)$ 和真值掩码 $M^*$ 的整体重叠度，缓解前背景极度不平衡。

两条梯度路径的分工很清楚：

```text
L_reg              → LLM grounding expert（学会在合适时机输出 <SEG>）
L_bce + L_dice     → Mask Decoder → T-projector → h_SEG → LLM grounding expert
```

论文没有给 $h_{\text{SEG}}$ 和 SAM 条件空间设计额外的显式对齐损失，所有任务共用同一个 `<SEG>` token，靠最终的 BCE 和 Dice 梯度顺着 T-projector 倒推回去，硬逼着 LLM 把“肝”“肾”“病灶”的区别编码进 $h_{\text{SEG}}$ 里。

## 结构上的取舍

拿它和前一篇读的 VILA-M3 放一起对比很有意思。VILA-M3 是外部工具调用，专家模型完全在计算图外面，不回传梯度；MedPLIB 把 SAM-Med2D 接进了端到端反传链路，让语言模型学会直接产出分割条件，同时又避开了让 LLM 自己去预测像素或从零训分割解码器的高成本。代价是双视觉编码器带来重复开销，而且像素精度很大程度上依然受限于 SAM-Med2D 自身的稠密表征上限。

*(注：本篇聚焦 MedPLIB 的双通路结构与 Stage III 梯度机制；具体损失权重、冻结细节与下游 OOD 评测口径需结合官方代码 `ShawnHuang497/MedPLIB` 进一步核对。)*
