---
title: 文章
layout: doc
aside: false
---

<header class="gz-epigraph">
  <p class="gz-epigraph-text">致知在格物，物格而后知至。</p>
  <p class="gz-epigraph-source">——《礼记·大学》</p>
</header>

<ul class="gz-index">
  <li>
    <span class="gz-date">2026-12-17</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/post-training-agent/domain-post-training">当一个垂类模型上线之后：关于后训练与模型可维护性的思考</a>
        <span class="gz-tag">后训练</span>
      </div>
      <span class="gz-entry-note">全参 SFT 与 LoRA 的能力取舍、固定指令下的训练信号、错例修复的作用范围，以及参数、规则与案例库的更新周期。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-12-06</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/papers/qwen4-35b-a3b">Qwen4-35B-A3B 架构笔记：20B N-gram 查表记忆与 1M 混合注意力</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">20B 静态 N-gram 查表与上下文门控、QSA + GDN 百万上下文、4 路门控残差与部署取舍。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-11-03</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/medical-multimodal/medical-multimodal-3d-vlm-frontier">3D 医学影像 VLM 的三条路线</a>
        <span class="gz-tag">医学多模态</span>
      </div>
      <span class="gz-entry-note">对比 Hulu-Med、U-VLM 与 3DMedAgent：切片序列、原生 3D U-Net 与解耦工具编排。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-09-21</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/post-training-agent/harness-engineering-self-improving-agents">Harness Engineering 与 Agent 自我改进</a>
        <span class="gz-tag">Agent</span>
      </div>
      <span class="gz-entry-note">以 PenguinHarness 为例，看模型权重之外的项目级评测、状态更新与回滚闭环。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-08-14</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/papers/deepseek-v4-hybrid-attention">DeepSeek-V4 混合注意力：CSA、HCA 与滑动窗口</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">面向百万上下文的三级注意力分工：局部原文窗口、4:1 稀疏检索与 128:1 全局强压缩。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-07-08</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/papers/scaling-laws-data">Scaling Laws, Carefully 的数据观</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">为什么公式里的 D 不能只看总 token 数，以及数据墙、重复训练与混合分布飘移的代价。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-05-22</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/papers/from-image-to-pixels">From Image to Pixels 论文阅读：双编码器与 &lt;SEG&gt; 条件分割</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">MedPLIB 如何用 CLIP + SAM-Med2D 双通路和 T-projector 把掩码梯度回传给 LLM。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-04-03</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/architecture/sequence-packing-and-neat-packing">Sequence Packing 与 neat_packing</a>
        <span class="gz-tag">训练系统</span>
      </div>
      <span class="gz-entry-note">块对角因果掩码、混合架构里 GDN 层的样本边界，以及推理为什么没有 Q Cache。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-02-19</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/papers/arpo">ARPO 论文阅读：熵驱动分叉采样的 Agentic RL</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">工具返回后按熵变分叉续写、标准 GRPO 优势的共享前缀抵消，以及规则奖励里的刷分口子。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2026-01-06</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/post-training-agent/ppo-grpo-dpo-post-training">PPO、GRPO 与 DPO</a>
        <span class="gz-tag">后训练</span>
      </div>
      <span class="gz-entry-note">基准线与优势估计、组内比较、离线成对偏好、常见变种和训练排障。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-11-18</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/architecture/apc-automatic-prefix-caching">APC 自动前缀缓存</a>
        <span class="gz-tag">推理系统</span>
      </div>
      <span class="gz-entry-note">vLLM 里的块哈希链、只缓存满块、extra keys 隔离、驱逐策略与命中排查。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-10-08</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/architecture/fsdp-and-zero-distributed-training">FSDP 与 ZeRO 分布式训练</a>
        <span class="gz-tag">分布式训练</span>
      </div>
      <span class="gz-entry-note">混合精度显存账本、三档切分与通信量推导、跨机瓶颈，以及与 TP/PP 的区别。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-08-24</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/diffusion-multimodal/bagel-unified-multimodal-architecture">BAGEL 架构拆解</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">MoT 双专家、广义因果掩码、CE 与 Rectified Flow 联合训练，以及新模态接入成本差异。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-07-19</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/papers/vila-m3">VILA-M3 论文阅读：给医疗 VLM 接上外部专科模型</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">CVPR 2025 医疗多模态全参 SFT 与外部专家工具编排，以及实验里的通用能力遗忘。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-06-14</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/architecture/rope-rotary-position-embedding">RoPE 旋转位置编码</a>
        <span class="gz-tag">模型架构</span>
      </div>
      <span class="gz-entry-note">二维旋转与相对距离、多组频率分工、rotate_half 排布、长度外推和 M-RoPE。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-05-11</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/papers/clip-siglip-dino">CLIP、SigLIP 与 DINO：图文对齐与视觉自监督</a>
        <span class="gz-tag">论文阅读</span>
      </div>
      <span class="gz-entry-note">对比图文对比学习与多视图自蒸馏，理清两类视觉编码器接入 VLM 时的接口差异。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-04-01</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/diffusion-multimodal/classifier-free-guidance">Classifier-free Guidance 原理及代码实现</a>
        <span class="gz-tag">扩散模型</span>
      </div>
      <span class="gz-entry-note">从 Classifier Guidance 推导到 CFG，以及在 Flux Diffusers 管线中实现 True CFG。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-03-14</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/diffusion-multimodal/flux-training-24g">24G 显存玩转 Flux 训练</a>
        <span class="gz-tag">扩散模型</span>
      </div>
      <span class="gz-entry-note">AI-Toolkit 与 ComfyUI-FluxTrainer 在 24G 显存下的 FP8 量化、梯度检查点与 Latent Cache。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-03-01</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/diffusion-multimodal/flux-controlnet">Flux ControlNet 原理</a>
        <span class="gz-tag">扩散模型</span>
      </div>
      <span class="gz-entry-note">Flux 双流与单流 Transformer 结构及 ControlNet 源码入口。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-02-27</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/diffusion-multimodal/comfyui-custom-nodes">ComfyUI 自定义节点开发实践</a>
        <span class="gz-tag">ComfyUI</span>
      </div>
      <span class="gz-entry-note">节点输入输出定义、注册机制与目标检测节点实现。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-02-17</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/diffusion-multimodal/comfyui-minimalist-portrait">ComfyUI 极简主义肖像工作流拆解</a>
        <span class="gz-tag">ComfyUI</span>
      </div>
      <span class="gz-entry-note">RMBG-2.0、Florence-2 + SAM、Flux FP8、LoRA 与 PuLID 组合工作流。</span>
    </div>
  </li>
  <li>
    <span class="gz-date">2025-02-17</span>
    <div class="gz-entry-body">
      <div class="gz-entry-head">
        <a class="gz-entry-title" href="/posts/diffusion-multimodal/inpainting-notes">关于 Inpainting 的一些研究</a>
        <span class="gz-tag">扩散模型</span>
      </div>
      <span class="gz-entry-note">Diffusion Inpainting 的通道拼接、掩码混合、strength 与 init_latents。</span>
    </div>
  </li>
</ul>
