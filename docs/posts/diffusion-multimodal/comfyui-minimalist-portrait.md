---
title: ComfyUI 极简主义肖像工作流拆解
date: 2025-02-17
description: 结合 RMBG-2.0、Florence-2 + SAM、Flux FP8、LoRA 与 PuLID 的人像重绘工作流解析。
---

# ComfyUI 极简主义肖像工作流拆解

<div class="gz-meta">2025-02-17 · 扩散与多模态</div>

参考：[工作流](https://openart.ai/workflows/datou/minimalist-portrait/ubwU2IrFLcJ4nkkPNwNc)

![工作流](/images/%E4%BA%BA%E7%89%A9%E8%82%96%E5%83%8Fwf.png)

## 模型准备

flux模型：
[flux](https://huggingface.co/Comfy-Org/flux1-dev/blob/main/flux1-dev-fp8.safetensors)

lora：
[人物风格](https://civitai.com/models/437067/organic-sauce-fluxpony?modelVersionId=1000905)
[极简主义](https://www.liblib.art/modelinfo/81c7f7400971452fb5afafbac5ec5a49)
[蒸馏模型（可选）](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha/blob/main/diffusion_pytorch_model.safetensors)

## 工作流拆解

### 去背景

这里使用RMBG-2.0模型做人像的提取，这个模型不仅可以做人像的提取，任何前后景分离的人物都可以做。

![去背景](/images/%E5%8E%BB%E9%99%A4%E8%83%8C%E6%99%AF.png)

### 生成prompt+人脸提取

这里使用florence模型做人脸检测+图片描述，检测的人脸bbox输入sam做人脸分割，这里做人脸分割主要为后面的叠图服务，不对模型效果产生影响。florence是微软推出的多模态大模型，他可以生成图像描述，以及zero-shot的目标检测分割任务。florence生成的图像描述（caption）将作为生成模型Flux的文本引导。

![florence+sam](/images/florence.png)

### 加载模型+模型推理

该工作流使用Flux1.dev fp8量化版本作为图像生成模型。配合“人物风格”+“极简主义”lora模型达到生成极简主义人物肖像的效果。另外还需配合PuLID模型达到换脸的效果。PuLID类似IP-Adapter都是Adapter模型。Adapter模型指的是在原先的图像生成网络去噪模块上建立旁支，以适配器的方式引导去噪过程中latent的生成（controlnet，lora也都是Adapter）达到即插即用的效果。训练时往往将去噪模块冻结只训练Adapter。

![Adapter示意图](/images/adapter.png)

![加载模型+模型推理](/images/%E5%8A%A0%E8%BD%BD%E6%A8%A1%E5%9E%8B.png)
