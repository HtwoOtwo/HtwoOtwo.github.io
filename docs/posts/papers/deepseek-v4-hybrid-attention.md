---
title: DeepSeek-V4 混合注意力：CSA、HCA 与滑动窗口
date: 2026-08-14
description: 拆解 DeepSeek-V4 面向百万上下文的三级注意力分工：局部滑动窗口、4:1 压缩稀疏检索 CSA 与 128:1 强压缩全局覆盖 HCA。
---

# DeepSeek-V4 混合注意力：CSA、HCA 与滑动窗口

<div class="gz-meta">2026-08-14 · 论文阅读</div>

把上下文推到 100 万 token，瓶颈卡在两处：每层历史 KV Cache 的显存占用随长度线性膨胀，且 decode 阶段每生成一个新 token，query 都要去扫前面全部历史 KV。DeepSeek-V4 技术报告给出的解法，是把长上下文拆成三级不同粒度的访问路径——**Sliding Window**、**CSA** 和 **HCA**，不再让一百万个历史 token 全部以原始粒度参与每层计算。

| 记忆粒度 | 对应模块 | 核心作用 |
| --- | --- | --- |
| 局部原文细节 | Sliding Window（窗口 128） | 保留最近 token 的未压缩 KV |
| 远程相关片段 | CSA（4:1 压缩 + top-k 检索） | 从较细压缩块中挑少量相关块精读 |
| 全局粗粒度背景 | HCA（128:1 强压缩 + dense） | 对全局摘要做全覆盖注意力，防止漏选 |

## CSA：先 4:1 压缩，再稀疏检索

CSA（Compressed Sparse Attention）的路径分三步：先把历史 hidden states 每 $m = 4$ 个 token 压成 1 条 compressed KV；再用一个轻量的 lightning indexer 给所有 compressed KV 打粗分、选出 top-$k$（DeepSeek-V4-Flash 取 `k = 512`，Pro 取 `k = 1024`）；最后主注意力只访问这批选中的 compressed KV 加上局部滑动窗口 KV。

里面的压缩不是简单平均池化，而是带可学习压缩权重与位置偏置的加权汇聚，并且让相邻压缩块存在部分重叠，减轻硬切块带来的边界信息损失。需要注意，lightning indexer 仍要低成本扫一遍全部 25 万条压缩候选，所以 CSA 并没有把总开销变成严格常数，而是把昂贵的主注意力锁死在几百到一千条候选上。

## HCA：128:1 强压缩，保留全局全覆盖

HCA（Heavily Compressed Attention）把压缩率拉大到 $m' = 128$，而且**不做 top-k 筛选**，直接对所有强压缩后的历史条目做 dense attention，再拼上局部窗口 KV。

在 1M token 上下文中，HCA 把整段历史压成约 $1{,}000{,}000 / 128 \approx 7{,}812$ 条全局摘要。虽然丢了不少细粒度字面细节，但它不依赖任何稀疏选择器——即便某段关键背景在 CSA 里漏选了，HCA 依然能提供稳定的全局兜底通道。

## Sliding Window：为什么 CSA 和 HCA 都带 128 窗口

CSA 和 HCA 内部都会挂一条窗口大小 `n_win = 128` 的滑动窗口支路，让当前 query 始终能直接看到最近 128 个未压缩 KV。这同时补了两个缺口：一是语言建模里相邻几十个词的局部依赖很强，压缩后容易失真；二是因果掩码要求 query 只能访问前面已经闭合的完整压缩块，当前 token 所在压缩块内部刚生成的邻居需要靠滑动窗口补齐。

## 1M 上下文下的访问量级对比

粗略看单层单步解码需要访问的历史 KV 行数（仅看量级，不含完整 FLOPs 换算）：

| 注意力路径 | 1M 上下文时主注意力访问的 KV 行数 | 角色 |
| --- | --- | --- |
| 标准 Dense Attention | 约 1,000,000 条 raw KV | 细节全，成本最高 |
| CSA（Pro / Flash） | 1,024 / 512 条 compressed KV + 128 条 raw KV | 远程细节精读 |
| HCA | 约 7,812 条 heavily compressed KV + 128 条 raw KV | 低成本全局覆盖 |

顺便提一个容易绕晕的形状问题：KV Cache 不是 $n \times n$ 方阵，而是两张按条目排列的表，形状都是 `n_kv_entries × d_head`；只有临时算出来的注意力打分矩阵才是 `n_query × n_kv_entries`（decode 时是 `1 × n_kv_entries`）。CSA 和 HCA 所谓的压缩 KV，本质上是把多行 token 级 KV 合成更少行，直接缩减 `n_kv_entries` 这一维。

## 在 DeepSeek-V4 里的层间排布

整体依然是 Transformer + DeepSeekMoE + mHC 残差与 MTP 的框架，不同规格的注意力层分配略有差异：

- **DeepSeek-V4-Flash（43 层）**：前 2 层用纯 Sliding Window Attention（SWA），第 2 层起交错排布 CSA 与 HCA（每层自带 128 滑动窗口支路）。
- **DeepSeek-V4-Pro（61 层）**：前 2 层直接上 HCA，后续层同样交错排布 CSA 与 HCA。

把三者放到一起看，思路很清晰：近处用原始窗口保语言流畅度，远处靠 CSA 挑少量压缩块保长程召回精度，全局靠 HCA 强压缩全覆盖防稀疏检索漏网。

*(注：本篇整理自 DeepSeek-V4 技术报告文本，层间交错的具体工程细节与效率数据以开源推理实现和最终正式版报告为准。)*
