---
title: RoPE 旋转位置编码
date: 2025-06-14
description: 二维旋转与相对距离、多组频率分工、rotate_half 排布、长度外推和 M-RoPE。
---

# RoPE 旋转位置编码

<div class="gz-meta">2025-06-14 · 架构与系统</div>

自注意力给两个 token 打分时，算的是 Query 和 Key 的点积：

$$
s = \frac{q \cdot k}{\sqrt{d}} = \frac{1}{\sqrt{d}} \sum_i q_i k_i = \frac{|q|\,|k|\cos\varphi}{\sqrt{d}}
$$

长度固定时，点积只取决于两个向量的夹角 $\varphi$，与词在序列里的先后顺序无关。如果不引入位置信息，“狗咬人”和“人咬狗”里，“咬”对“狗”的注意力打分完全一样。

理想的位置编码需要同时满足两点：第一，能区分相对前后（狗在“咬”前面 1 位和后面 1 位，分数不同）；第二，对绝对偏移不敏感（句子整体往后移 10 位，词与词的相对距离没变，分数也应该保持一致）。

早期 Transformer 把位置向量 $p_m$ 直接加到词向量 $x_m$ 上。把 $(x_m + p_m) \cdot (x_n + p_n)$ 展开后，内容和位置交叉成了 4 项，相对距离只能靠参数间接拟合，且超出训练长度的新位置很难处理。RoPE（Rotary Position Embedding，出自 RoFormer）改用旋转矩阵，把位置直接乘进每层的 $q$ 和 $k$。

## 二维平面上的旋转

在二维平面上，把向量 $(x, y)^\top$ 逆时针旋转角度 $\alpha$，对应的矩阵是：

$$
R(\alpha) = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}, \qquad
R(\alpha)\begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} x\cos\alpha - y\sin\alpha \\ x\sin\alpha + y\cos\alpha \end{pmatrix}
$$

旋转矩阵满足三条基本性质：正交保长度（$R^\top R = I$，只改方向不改模长）、角度可叠加（$R(\alpha)R(\beta) = R(\alpha + \beta)$），以及转置等于反向旋转（$R(\alpha)^\top = R(-\alpha)$）。

给第 $m$ 个位置的向量旋转 $m\theta$（记作 $R_m = R(m\theta)$）。把位置 $m$ 的 $q$ 和位置 $n$ 的 $k$ 各自旋转后再做点积：

$$
(R_m q) \cdot (R_n k) = q^\top R_m^\top R_n k = q^\top R(-m\theta) R(n\theta) k = q^\top R\big((n-m)\theta\big) k
$$

等式右边只剩下相对位置 $n - m$，单独的 $m$ 和 $n$ 抵消掉了。

用具体数字算一遍更直观。设 $\theta = 30^\circ$，$q = (1, 0)$（方向 $0^\circ$），$k = (0.6, 0.8)$（单位长度，方向 $53.13^\circ$）：

| 情形 | $q$ 旋转后方向 | $k$ 旋转后方向 | 夹角 | 点积 |
| --- | --- | --- | --- | --- |
| 不加位置 | $0^\circ$ | $53.13^\circ$ | $53.13^\circ$ | $0.6$ |
| $m=2,\ n=5$ | $60^\circ$ | $203.13^\circ$ | $143.13^\circ$ | $-0.8$ |
| $m=12,\ n=15$（整体后移 10） | $360^\circ = 0^\circ$ | $503.13^\circ = 143.13^\circ$ | $143.13^\circ$ | $-0.8$ |
| $m=5,\ n=2$（前后互换） | $150^\circ$ | $113.13^\circ$ | $-36.87^\circ$ | $0.8$ |

旋转本身只依赖各自的绝对位置 $m$ 和 $n$，相对位置是在点积这一步自动出来的。用复数也能写出同样的推导：把 $(x, y)$ 记成 $x + iy$，旋转 $m\theta$ 相当于乘 $e^{im\theta}$，点积对应 $\operatorname{Re}[q\,\bar{k}]$，指数相乘后同样只留 $e^{i(m-n)\theta}$。

## 推广到高维：不同转速的分组

实际模型里一个 head 往往有 128 维。向量内积可以按维度分组相加，所以 RoPE 把 $d$ 维分成 $d/2$ 组，每组 2 维各自做二维旋转，等价于乘一个 $d/2$ 块的块对角矩阵。每组点积只依赖 $n - m$，总点积也就只依赖 $n - m$。

这些组的转速不能相同。上面例子里 $\theta = 30^\circ$，每 12 个位置就转满一圈，距离 3 和距离 15 在它眼里没有区别。就像看表，只看秒针分不清 3:00:10 和 3:01:10，还要看分针和时针。RoPE 给第 $i$ 组分配按几何级数递减的转速：

$$
\theta_i = \text{base}^{-2i/d}, \qquad i = 0, 1, \dots, \frac{d}{2}-1
$$

以 Llama 常用的 $d = 128$（64 组）、$\text{base} = 10000$ 为例，第 0 组每个位置转 1 弧度（约 $57.3^\circ$），往后每组乘约 $0.866$：

| 组号 $i$ | 单步转角 | 转满一圈约需 token 数 | 尺度参考 |
| --- | --- | --- | --- |
| 0 | $57.3^\circ$ | 6 | 相邻词 |
| 16 | $5.73^\circ$ | 63 | 单句内 |
| 32 | $0.573^\circ$ | 628 | 段落间 |
| 48 | $0.0573^\circ$ | 6,283 | 跨页 |
| 63 | $0.0066^\circ$ | 约 54,000 | 整本书 |

这种多频率设计顺带产生了远程衰减的性质。假设 $q$ 和 $k$ 内容相同：距离为 0 时所有组的夹角都是 0，$\cos$ 全是 1，分数最高；距离拉远后，高频组已经转过很多圈，各组夹角分散，$\cos$ 有正有负互相抵消，只剩少量低频组还接近 1，因此分数的上界随距离下降（实际曲线会有波动，并非严格单调）。调大 `base` 会放慢低频组，减缓衰减，这也是长上下文模型通常把 `base` 调大的原因（Llama 2 是 `10000`，Llama 3 是 `500000`）。

## 代码实现与维度配对

写代码时不需要真的构造 $d \times d$ 矩阵。把二维旋转按列拆开，就是：

$$
R(\alpha)v = \cos\alpha \cdot v + \sin\alpha \cdot R(90^\circ)v
$$

其中逆时针转 $90^\circ$ 只是把 $(x, y)$ 换成 $(-y, x)$。下面是 HuggingFace Llama 风格的常见写法：

```python
import torch

# 角度表只跟位置和 base 有关，所有层、所有 head 共用
inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))  # [d/2]
freqs = torch.outer(positions, inv_freq)                            # [seq, d/2]
emb = torch.cat((freqs, freqs), dim=-1)                             # [seq, d]
cos, sin = emb.cos(), emb.sin()

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

实现时有几个容易踩坑的地方：

- `torch.outer(positions, inv_freq)` 做的是外积，把长度 `seq` 的位置向量和长度 `d/2` 的转速向量两两相乘，直接铺成 `[seq, d/2]` 的角度表，格子 `(m, i)` 存的就是 $m\theta_i$。
- RoFormer 原论文把相邻两维配成一对（0 和 1、2 和 3），而 HuggingFace 的 Llama 实现把前半和后半配对（第 $i$ 维配第 $i + d/2$ 维，因此 `freqs` 要拼接两遍）。两种排法数学上等价，但做权重转换或手写自定义算子时必须对齐，混用会导致输出直接出错。
- 推理链路是 `x -> Wq/Wk/Wv -> 对 q、k 做 RoPE -> 存入 KV Cache -> attention`。KV Cache 里存的是旋转之后的 $k$，decode 阶段新 token 只要按自己的位置旋转，缓存里的历史 $k$ 不用改动，可以直接配合 FlashAttention 和 PagedAttention。

## 长度外推

假设模型只在 4K 长度上训练过，推理时拉到 32K，最先出问题的是低频慢指针。高频快指针在 4K 训练里早就转过几百圈，整个圆周的角度都见过；慢指针在训练时只转过一小段弧，推理变长后会进入训练从未见过的角度区间。

几种常见外推方法都在处理同一件事，即避免慢指针转进未知角度，同时尽量少损快指针的近距离分辨力：

- **位置插值（PI）**：把位置 $m$ 线性压缩为 $m \cdot L_{\text{train}} / L_{\text{new}}$。慢指针被拉回训练范围，但快指针也被同步压扁，相邻 token 的角度差变小，通常需要少量微调恢复。
- **NTK-aware / 调大 `base`**：不改位置编号，直接增大 `base`。$i = 0$ 时 $\theta_0 = 1$ 几乎不受影响，而 $i$ 越大转速降得越多，相当于拉慢远距离指针而保住近距离精度。
- **YaRN**：按频率分段处理，快指针保持不变，慢指针做插值，中频平滑过渡，同时补一点注意力温度修正。

## 多模态扩展：M-RoPE

文本是一维序列，图片和视频带有空间与时间坐标。Qwen2-VL 的 M-RoPE 把 $d/2$ 组指针拆成三份，分别由时间 $t$、高度 $h$、宽度 $w$ 驱动：纯文本 token 令 $t = h = w$ 为同一编号，退化成普通一维 RoPE；图片 patch 上下相邻只差 $h$，左右相邻只差 $w$，点积自然同时感知两个方向的距离；图片之后的文本从图片最大位置编号加 1 继续排。相对位置从标量变成 $(\Delta t, \Delta h, \Delta w)$，旋转和点积抵消的原理没有变。

## 几个常见疑问

**为什么不旋转 $v$？** 位置信息只需要作用于 $q \cdot k$ 的注意力权重计算，决定“谁关注谁”。$v$ 是要加权汇总的内容，旋转 $v$ 会把随位置变化的相位混进输出向量里。

**为什么每层都要转，不在输入层转一次？** 每层的 $q$、$k$ 都要经过该层独立的线性投影 $W_q$、$W_k$。经过线性变换混合各维后，第一层加上的旋转不再保持正交旋转矩阵的形式，$(R_m q) \cdot (R_n k) = q^\top R_{n-m} k$ 也就不再成立。

**RoPE 有可学习参数吗？** 没有。`cos` 和 `sin` 表完全由位置和 `base` 决定，模型通过训练每层的 $W_q$ 和 $W_k$，自己决定把局部特征和长程特征分配到哪几组频率上。
