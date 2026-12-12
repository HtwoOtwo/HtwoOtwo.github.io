---
title: 关于 Inpainting 的一些研究
date: 2025-02-17
description: 拆解 Diffusion Inpainting 的 UNet 通道拼接、掩码混合、strength 与 init_latents 机制。
---

# 关于 Inpainting 的一些研究

<div class="gz-meta">2025-02-17 · 扩散与多模态</div>

PS：为了更好地解释原理以及概念的统一，代码中的一些变量可能与diffusers源码有一定出入。

## Inpainting原理

inpainting模型是通过特殊训练的diffusion模型，unet的输入为 

`latent_model_input = torch.cat([latents, mask, masked_image_latents], dim=1)`

![unnet input](/images/inpaintinginput.png)
unet的输入是latents，mask，masked_image_latents concat在一起的tensor，masked_image_latents包含了mask以外的图像信息，能够保证inpainting模型在mask区域生成的图像能够过度自然。

每一步去噪会做：

`latents = (1 - init_mask) * init_latents_proper + init_mask * latents`

这一步保证了去噪只在mask区域进行，其他区域则依然是init_latents_proper（image_latents）所以能保证原图其他部分不被修改，但值得注意的是，由于vae encoder，decoder带来的损失，并非像素值完全相等。

## 如何提高inpainting的效果

从原理上讲，提高inpainting效果，可以通过 init_mask * latents入手，其中init_mask可以做些许膨胀这样可以使得过度更加自然。当strength<1時latents（init_latents）由原图掩码区域初始化加噪而来，对结果影响也十分巨大，生成的物体往往受到原物体的影响，通过适当fill和blur可以消除原物体的影响使得inpainting生成更加彻底纯粹。当然strength=1时init_latents是纯噪声，fill和blur则不起作用。

如果inpainting效果仍然不佳，或者想要对inpainting的内容做更强的控制，一般可以选择微调inpainting模型或者使用adapter方法，例如IPAdapter，通过参考图的形式更好地控制生成内容。

## 关于init_latents

我们将第一步去噪的latents称为init_latents, image2image的init_latents是image通过vae编码 + random noise 得来

```python
init_latents = retrieve_latents(self.vae.encode(image), generator=generator)
init_latents = self.scheduler.add_noise(init_latents, noise, timestep)
```

text2image的init_latents就是random noise，当然也可以设置strength<1少加点噪声，多考虑一些image的latent。

```python
is_strength_max = strength==1.0
noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
init_latents = noise if is_strength_max else self.scheduler.add_noise(image_latents, noise, timestep)
```

如果在init_latents中考虑了原图的成分，那么最后生成的图片会带有明显的原图风格。
