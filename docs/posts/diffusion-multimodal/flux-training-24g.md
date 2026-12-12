---
title: 24G 显存玩转 Flux 训练
date: 2025-03-14
description: 拆解 AI-Toolkit 与 ComfyUI-FluxTrainer 如何在 24G 消费级显存上靠 FP8 量化、梯度检查点与 Latent Cache 训动 Flux。
---

# 24G 显存玩转 Flux 训练

<div class="gz-meta">2025-03-14 · 扩散与多模态</div>

## AI-Toolkit

[AI-Toolkit](https://github.com/ostris/ai-toolkit)是一个高效的本地化Diffusion-like模型微调工具。它以process为执行的基本单位，每个process会有一个run函数。Flux训练过程在BaseSDTrainProcess中执行。

```python
# jobs/process/BaseSDTrainProcess.py#1456
...
self.hook_after_sd_init_before_load()
# run base sd process run
self.sd.load_model()
self.sd.add_after_sample_image_hook(self.sample_step_hook)
...
```

我们知道光Flux的transformer模块大小就有23.8G如此大的模型基本不可能直接加载到24G显存的消费级显卡上。如果想要顺利训练必须要使用一些trick。我们来看看AI-Toolkit是怎么管理VRAM的。

### 模型加载

模型加载部分主要是量化

```python
# toolkit/stable_diffusion_model.py#L737
if self.model_config.quantize: # True
    # patch the state dict method
    patch_dequantization_on_save(transformer)
    quantization_type = qfloat8
    self.print_and_status_update("Quantizing transformer")
    quantize(transformer, weights=quantization_type, **self.model_config.quantize_kwargs)
    freeze(transformer)
    transformer.to(self.device_torch)
else:
    transformer.to(self.device_torch, dtype=dtype)
```

这里要注意的是patch_dequantization_on_save(transformer)，因为一旦执行 freeze(transformer)意味着参数实现了量化，参数的值会发生改变(除以一个scale)。保存时需要反量化（乘scale），恢复原来的值：

```python
# toolkit/dequantize.py#L8
# hacks the state dict so we can dequantize before saving
def patch_dequantization_on_save(model):
    model.orig_state_dict = model.state_dict
    model.state_dict = partial(hacked_state_dict, model)

def hacked_state_dict(self, *args, **kwargs):
    orig_state_dict = self.orig_state_dict(*args, **kwargs)
    new_state_dict = {}
    for key, value in orig_state_dict.items():
        if key.endswith("._scale"):
            continue
        if key.endswith(".input_scale"):
            continue
        if key.endswith(".output_scale"):
            continue
        if key.endswith("._data"):
            key = key[:-6]
            scale = orig_state_dict[key + "._scale"]
            # scale is the original dtype
            dtype = scale.dtype
            scale = scale.float()
            value = value.float()
            dequantized = value * scale # NOTE 保存时候的时候，量化的值需要乘以scale
            
            # handle input and output scaling if they exist
            input_scale = orig_state_dict.get(key + ".input_scale")
            
            if input_scale is not None:
                # make sure the tensor is 1.0
                if input_scale.item() != 1.0:
                    raise ValueError("Input scale is not 1.0, cannot dequantize")
                
            output_scale = orig_state_dict.get(key + ".output_scale")
            
            if output_scale is not None:
                # make sure the tensor is 1.0
                if output_scale.item() != 1.0:
                    raise ValueError("Output scale is not 1.0, cannot dequantize")
            
            new_state_dict[key] = dequantized.to('cpu', dtype=dtype)
        else:
            new_state_dict[key] = value
    return new_state_dict # NOTE 反量化的值
```

同样被量化的还有T5文本编码器：

```python
# toolkit/stable_diffusion_model.py#L768
if self.model_config.quantize_te:
    if self.is_flex2:
        self.print_and_status_update("Quantizing LLM")
    else:
        self.print_and_status_update("Quantizing T5")
    # NOTE T5比较大也需要量化
    quantize(text_encoder_2, weights=qfloat8)
    freeze(text_encoder_2)
    flush() #清空cuda缓存
```

CLIP模型小所以就不量化，并且我们不训练文本编码器所以也就无需dequantization了。vae对出图效果影响巨大，一般我们不做量化。

### 训练及数据处理

训练时记得开启梯度检查点，梯度检查点 gradient_checkpointing 的工作原理是在反向传播时， 重新计算深度神经网络的中间值（而通常情况是在前向传播时存储的）。 这个策略是用时间（重新计算这些值两次的时间成本）来换空间（提前存储这些值的内存成本）

```python
# toolkit/stable_diffusion_model.py
if self.train_config.gradient_checkpointing:
    # if has method enable_gradient_checkpointing
    if hasattr(unet, 'enable_gradient_checkpointing'):
        unet.enable_gradient_checkpointing()
```

加载LoRA，后面会开坑详细讲一下LoRA构建的全流程，以及自定义adapters

```python
# toolkit/stable_diffusion_model.py#L1586
self.network = NetworkClass(...
```

数据处理部分做了latent cache，将训练图片过vae得到的latent保存到disk，避免每个epoch都重复计算latent。

```python
# toolkit/data_loader.py#L518
def setup_epoch(self):
# 在第一个epoch做初始化
    if self.epoch_num == 0:
        # initial setup
        # do not call for now
        if self.dataset_config.buckets:
            # setup buckets
            self.setup_buckets()
        if self.is_caching_latents:
            self.cache_latents_all_latents()
        if self.is_caching_clip_vision_to_disk:
            self.cache_clip_vision_to_disk()
    else:
        if self.dataset_config.poi is not None:
            # handle cropping to a specific point of interest
            # setup buckets every epoch
            self.setup_buckets(quiet=True)
    self.epoch_num += 1
```

### 总结

1. 模型加载时做fp8量化，整个计算过程建议使用bf16。`freeze(transformer)`意味着将模型权重转化为了fp8但是由于现在pytorch底层还不支持fp8的运算，所以真正计算时，optimum-quanto底层是将参与计算的weight是通过`dequantized = value * scale`（optimum-quanto一般采用的都是线性量化）反量化并upcast到bf16的，value是量化后的值。
2. latent cache，将latent做本地缓存减少对vae的调用。
3. AI-Toolkit貌似没有做model offload，但实际上offloading虽然影响速度，但是能够进一步节省VRAM。Comfyui-FluxTrainer是做offloading的。
4. 实测下来AI-Toolkit大概会用22G的VRAM。

## 原生diffusers

使用diffusers训练好处在于对模型的完全可控，但是显存的优化是一个挑战。一般有两个方向：
    1. Quantification（量化） 2. Offloading

### 关键代码

```python
 # flux1-dev-fp8.safetensors是 Flux.to(torch.float8_e4m3fn)得来，极大地降低了模型的存储大小
transformer = FluxTransformer2DModel.from_single_file("flux1-dev-fp8.safetensors", torch_dtype=torch.float8_e4m3fn)
transformer.requires_grad_(False)

vae = AutoencoderKL.from_single_file("flux1-dev-fp8.safetensors")
vae.requires_grad_(False)
vae.to(accelerator.device, dtype=weight_dtype)

...
            
target_modules = [
    "attn.to_k",
    "attn.to_q",
    "attn.to_v",
    "attn.to_out.0",
    "attn.add_k_proj",
    "attn.add_q_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "ff.net.0.proj",
    "ff.net.2",
    "ff_context.net.0.proj",
    "ff_context.net.2",
]
# now we will add new LoRA weights to the attention layers
transformer_lora_config = LoraConfig(
    r=args.rank,
    lora_alpha=args.rank,
    init_lora_weights="gaussian",
    target_modules=target_modules,
)

transformer.add_adapter(transformer_lora_config)
from diffusers.hooks import apply_layerwise_casting, apply_group_offloading

transformer._skip_layerwise_casting_patterns = None
apply_layerwise_casting(transformer, 
                        storage_dtype=torch.float8_e4m3fn, 
                        compute_dtype=torch.bfloat16, 
                        skip_modules_pattern=["norm", "proj_out", "lora"],)

onload_device = torch.device("cuda:0")
offload_device = torch.device("cpu")
apply_group_offloading(transformer, 
                        onload_device=onload_device, 
                        offload_device=offload_device, 
                        num_blocks_per_group=8,)

for name, module in transformer.named_modules():
    # NOTE 这些层对结果影响很大，一般不降精度,一次性全部upcast到bf16（原来是fp8）
    if "norm" in name.lower() or "lora" in name.lower() or "proj_out" in name.lower():
        for param_name, param in module.named_parameters():
            param.data = param.data.to(torch.bfloat16) 
```

代码中主要运用了两个关键技术

1. apply_layerwise_casting

 storage_dtype：模型存储时类型（量化类型fp8）

 compute_dtype：模型计算时类型，在计算时upcast到此精度（bf16）

 skip_modules_pattern：跳过的模块
2. apply_group_offloading

 gradient_checkpointing 技术是和apply_group_offloading冲突的，由于`if self.group.onload_leader == module`条件判断的存在导致由于参数的变化反向传播时并没有进行device swap。apply_group_offloading仿佛只是为推理设计的。如果需要apply_group_offloading在反向传播时依然生效需要修改~/hooks/group_offloading.py/GroupOffloadingHook

```python
class GroupOffloadingHook(ModelHook):
    r"""
    A hook that offloads groups of torch.nn.Module to the CPU for storage and onloads to accelerator device for
    computation. Each group has one "onload leader" module that is responsible for onloading, and an "offload leader"
    module that is responsible for offloading. If prefetching is enabled, the onload leader of the previous module
    group is responsible for onloading the current module group.
    """

    _is_stateful = False

    def __init__(
        self,
        group: ModuleGroup,
        next_group: Optional[ModuleGroup] = None,
    ) -> None:
        self.group = group
        self.next_group = next_group

    def initialize_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        if self.group.offload_leader == module:
            self.group.offload_()
        return module

    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        # If there wasn't an onload_leader assigned, we assume that the submodule that first called its forward
        # method is the onload_leader of the group.
        if self.group.onload_leader is None:
            self.group.onload_leader = module

        # If the current module is the onload_leader of the group, we onload the group if it is supposed
        # to onload itself. In the case of using prefetching with streams, we onload the next group if
        # it is not supposed to onload itself.
        
        # NOTE 在反向传播时由于参数更新，self.group.offload_leader == module不再成立，但是为了能够顺利on/offload，所以不进行判断
        # if self.group.onload_leader == module:
        if self.group.onload_self:
            self.group.onload_()
        if self.next_group is not None and not self.next_group.onload_self:
            self.next_group.onload_()

        args = send_to_device(args, self.group.onload_device, non_blocking=self.group.non_blocking)
        kwargs = send_to_device(kwargs, self.group.onload_device, non_blocking=self.group.non_blocking)
        return args, kwargs

    def post_forward(self, module: torch.nn.Module, output):
        # NOTE 在反向传播时由于参数更新，self.group.offload_leader == module不再成立，但是为了能够顺利on/offload，所以不进行判断
        # if self.group.offload_leader == module:
        self.group.offload_()
        return output
```

### 总结

使用原生diffusers进行训练需要注意使用量化和offloading，当然更多的tricks例如latent cache也是多多益善。对于初学者我还是建议使用AI-Toolkit进行模型的微调，因为AI-Toolkit内部还是有着大量的细节帮助我们管理计算资源，使得我们可以把精力放在模型训练这件事本身上。
