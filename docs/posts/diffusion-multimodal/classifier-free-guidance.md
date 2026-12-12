---
title: Classifier-free Guidance 原理及代码实现
date: 2025-04-01
description: 从 Classifier Guidance 贝叶斯推导到 CFG，以及在 Flux Diffusers 管线中手写 True CFG。
---

# Classifier-free Guidance 原理及代码实现

<div class="gz-meta">2025-04-01 · 扩散与多模态</div>

## Classifier Guidance

在介绍Classifier-free Guidance（CFG）之前必须了解什么是Classifier Guidance。我们先简单回顾一下什么是diffusion model。diffusion就是一个去噪的过程：

![diffusion process](/images/diffusion.png)

给定$x_t$我们的目的是求出

$$
q_{\theta}(x_{t-1}|x_{t})\sim\mathcal{N}(x_{t-1},\mu_{\theta}(x_{t},t),\Sigma_{\theta}(x_{t},t))
$$

最重要的部分是求出该分布的均值，如果我们求出了均值，我们甚至可以简单地使用均值作为$x_{t-1}$（方差为0，$x_{t-1}[i][j]$的高斯分布退化为均值本身）我们可以通过以下公式估算均值

$$
\mu_{\theta}(x_{t},t)={\frac{1}{\sqrt{\alpha_{t} }} }x_{t}+{\frac{1-\alpha_{t} }{\sqrt{\alpha_{t} }} }\nabla\log p(x_{t})
$$

$\nabla\log p(x_{t})$可以用神经网络近似表示：$\nabla\log p(x_{t})\approx s_{\theta}(x_{t},t)$从而得到

$$
\mu_{\theta}(x_{t},t)={\frac{1}{\sqrt{\alpha_{t} }} }x_{t}+{\frac{1-\alpha_{t} }{\sqrt{\alpha_{t} }} }s_{\theta}(x_{t},t)
$$

我们把均值替换为$x_{t-1}$，去掉一些系数，加号换成减号（系数无所谓这些都可以通过网络近似表示）得到

$$
x_{t-1}=x_{t}-s_{\theta}(x_{t},t)
$$

是不是觉得很熟悉？$s_{\theta}(x_{t},t)$作为模型输出就是t时刻$x_{t}$到$x_{t-1}$预测的噪声。当然这些都是无条件生成，如果我们在t时刻加入一些condition，例如类别$y$，${p(x_{t}\mid y)}$就成了Classifier Guidance:

$$
\mu_{\theta}(x_{t},t)={\frac{1}{\sqrt{\alpha_{t} }} }x_{t}+{\frac{1-\alpha_{t} }{\sqrt{\alpha_{t} }} }\nabla\log p(x_{t}|y)
$$

根据贝叶斯理论：

$$
\nabla\log p(x_{t}|y)=\nabla\log\left({\frac{p(x_{t})p(y|x_{t})}{p(y)} }\right)=\nabla\log p(x_{t})+\nabla\log p(y|x_{t})
$$

$p(y)$是个常数，我们将其忽略。第一项是之前的无条件去噪网络的输出，第二项可以是一个分类网络的输出。我们可以使用 $\lambda$来调节Classifier的强度,$\nabla\log p(x_{t}|y)=\text{noise\_pred}=\nabla\log p(x_{t})+\lambda\nabla\log p(y|x_{t})$

## Classifier-free Guidance

CFG目的在于抛弃 $\log p(y|x_{t})$这个分类网络，所以我们要尽可能消掉这一项 。只需要在Classifier Guidance的基础上做一点点修改，将

$$
\nabla_{x_{t} }\log p(y|x_{t})=\nabla_{x_{t} }\log p(x_{t}|y)-\nabla_{x_{t} }\log p(x_{t})
$$

带入 $\nabla\log p(x_{t})+\lambda\nabla\log p(y|x_{t})$得到：

$$
\begin{aligned}
\nabla\log p(x_{t})+\lambda\nabla\log p(y\mid x_{t}) &= \nabla_{x_{t}}\log p(x_{t})+\lambda\left(\nabla_{x_{t}}\log p(x_{t}\mid y)-\nabla_{x_{t}}\log p(x_{t})\right) \\
&= \nabla_{x_{t}}\log p(x_{t})+\lambda\nabla_{x_{t}}\log p(x_{t}\mid y)-\lambda\nabla_{x_{t}}\log p(x_{t}) \\
&= \lambda\nabla_{x_{t}}\log p(x_{t}\mid y)-(\lambda-1)\nabla_{x_{t}}\log p(x_{t})
\end{aligned}
$$

我们将 $\nabla_{x_{t} }\log p(x_{t}|y)$称作有条件生成 $s_{\theta}(x_{t},y,t)$，整理得到：

$$
x_{t-1}=x_{t}-\text{noise\_pred} \ where \ \text{noise\_pred}=\lambda s_{\theta}(x_{t},y,t)+(\lambda-1)s_{\theta}(x_{t},t) = s_{\theta}(x_{t},t)+\lambda(s_{\theta}(x_{t},y,t)-s_{\theta}(x_{t},t))
$$

condition $y$一般就是我们的text prompts。

## 代码实战

Flux是flow matching模型，理论上是不带CFG的

```python
# raw flux no cfg
with self.progress_bar(total=num_inference_steps) as progress_bar:
    for i, t in enumerate(timesteps):
        if self.interrupt:
            continue

        self._current_timestep = t
        if image_embeds is not None:
            self._joint_attention_kwargs["ip_adapter_image_embeds"] = image_embeds
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timestep = t.expand(latents.shape[0]).to(latents.dtype)

        noise_pred = self.transformer(
            hidden_states=latents,
            timestep=timestep / 1000,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            joint_attention_kwargs=self.joint_attention_kwargs,
            return_dict=False,
        )[0]
```

按照之前的思路和推导我们可以加上CFG，这里我们将negative prompt作为uncondition input。这里用到了一个trick，将`negative_prompt_embeds`和`prompt_embeds`concat在一起，配合两份concat的latent做一次前向传播得到noise_pred（相当于batchsize=2），然后拆开就能得到`negative_prompt_embeds`对应的pred和`prompt_embeds`对应的pred。

```python
# flux with cfg
if do_true_cfg:
    # Concatenate embeddings
    prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
    pooled_prompt_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)

...
with self.progress_bar(total=num_inference_steps) as progress_bar:
    for i, t in enumerate(timesteps):
        if self.interrupt:
            continue
# pos_latents和neg_latents concat一起，做一次forward
        latent_model_input = torch.cat([latents] * 2) if do_true_cfg else latents

        # handle guidance
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latent_model_input.shape[0])
        else:
            guidance = None

        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timestep = t.expand(latent_model_input.shape[0]).to(latent_model_input.dtype)

        noise_pred = self.transformer(
            hidden_states=latent_model_input,
            timestep=timestep / 1000,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            joint_attention_kwargs=self.joint_attention_kwargs,
            return_dict=False,
        )[0]

        if do_true_cfg:
    # pos_latents和neg_latents预测的结果在这里分开
            neg_noise_pred, noise_pred = noise_pred.chunk(2)
            noise_pred = neg_noise_pred + true_cfg * (noise_pred - neg_noise_pred)
```

## 参考

[Understand Classifier Guidance and Classifier-free Guidance in diffusion models via Python pseudo-code](https://medium.com/@baicenxiao/understand-classifier-guidance-and-classifier-free-guidance-in-diffusion-model-via-python-e92c0c46ec18)
