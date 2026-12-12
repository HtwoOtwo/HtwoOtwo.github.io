---
title: Flux ControlNet 原理
date: 2025-03-01
description: Flux Double-Stream / Single-Stream Transformer 结构与 ControlNet 源码入口笔记。
---

# Flux ControlNet 原理

<div class="gz-meta">2025-03-01 · 扩散与多模态</div>

代码：
[pipeline](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux/pipeline_flux_controlnet.py#L174)
[controlnet](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/controlnets/controlnet_flux.py#L41)

## Flux模型结构

Flux模型的去噪模块”transformer”(可以理解为sd的去噪模块unet)由19个double stream transformer blocks（transformer_blocks）和38个single stream transformer blocks（single_transformer_blocks）
