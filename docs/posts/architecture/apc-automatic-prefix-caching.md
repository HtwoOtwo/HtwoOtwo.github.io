---
title: APC 自动前缀缓存
date: 2025-11-18
description: vLLM 里的块哈希链、只缓存满块、extra keys 隔离、驱逐策略与命中排查。
---

# APC 自动前缀缓存

<div class="gz-meta">2025-11-18 · 架构与系统</div>

多个请求共享同一段长前缀时（例如固定的 system prompt、工具定义或多轮对话历史），如果没有缓存，后来的请求会在 prefill 阶段把这段前缀的 K 和 V 原样重算一遍。APC（Automatic Prefix Caching）把已经算好的前缀 KV 块留在显存块池里，新请求开头一致就直接复用，只算后面不同的部分，从而压低 TTFT。

下面以 vLLM 为例拆解它的具体机制。为了方便数块，下文示例统一约定：1 个汉字算 1 个 token，`block_size = 4`（vLLM 线上默认通常是 16）。

## 块哈希链

PagedAttention 把一条序列的 KV Cache 按固定 `block_size` 切成物理块。APC 为每个装满的块计算哈希，登记到一张 `block_hash -> 物理块` 索引表里。每个块的哈希把前一块的哈希也带了进去：

$$
h_i = H\big(h_{i-1},\ \text{本块 token ids},\ \text{extra\_keys}\big), \qquad h_0 = \text{ROOT}
$$

```text
Prompt: [你是一个] [乐于助人] [的助手。] [写首诗]
           Block 1    Block 2    Block 3   Block 4 (未满)
             │          │          │
h1 = H(ROOT, B1) ──▶ h2 = H(h1, B2) ──▶ h3 = H(h2, B3)
```

因为 $h_i$ 链式依赖前面的所有块，第 $i$ 块哈希相同，就等价于从开头一直到第 $i$ 块末尾的 token 全部一致。

新请求进来时，引擎按同样方式逐块算哈希，从第 1 块开始查表：查到就直接引用对应物理块；遇到第一个查不到的块就停下，从这里开始正常 prefill，并把新算出的满块登记进表。以 12 token 共享前缀「你是一个乐于助人的助手。」为例，一个 17 token 的新请求如果前 12 个字相同，就会命中 12 个 token（`num_cached_tokens = 12`），只算剩余 5 个。

如果把第 2 块里的「乐于助人」改成「热心助人」，第 3 块「的助手。」虽然字面没变，但它的哈希输入依赖第 2 块的哈希，所以第 3 块也会 miss。因果注意力里，后面 token 的 K、V 依赖前面所有 token 的隐状态，前文一变，后文的 KV 必然不同，不能复用。因此 APC 只匹配严格前缀。

## 只缓存满块

如果两个请求分别是「你是一个乐于助人的助手。写首诗」（15 token）和「你是一个乐于助人的助手。写首词」（15 token），它们共享前 14 个字，但 `num_cached_tokens` 只有 12。

原因在于第 4 块只填了 3 个 token，还没到 `block_size = 4`。不满的块在 decode 阶段还会继续写入新 token，内容还没定型，无法共享。只有写满后，引擎才会算哈希并入表。在默认 `block_size = 16` 下，1000 token 的共享前缀最多命中 $62 \times 16 = 992$ 个 token，监控里看到的 `cached_tokens` 略小于共享前缀长度是正常的块对齐现象。

## 文字相同也要隔离：`extra_keys`

KV 不只由 token id 决定，还取决于权重和输入图像。哈希公式里的 `extra_keys` 就是用来做隔离的：

| extra key | 隔离原因 | 漏放进哈希的后果 |
| --- | --- | --- |
| LoRA ID | 不同 adapter 权重不同，相同文字算出的 KV 不同 | 复用错别套权重的 KV，输出错乱 |
| 图片 hash | 图片常展开为相同的占位 token id，只看 token id 区分不出图 | 复用了上一张图的视觉 KV，回答内容张冠李戴 |
| `cache_salt` | 多租户隔离；缓存命中会缩短 TTFT | 跨租户可通过首字延迟差异推测他人 prompt（侧信道泄露） |

只要这几项之一不同，第 1 块哈希就会分叉，整段前缀强制 miss，`num_cached_tokens` 为 0。

## 显存不足时的驱逐

KV 块池容量固定，缓存块只有在引用计数降到 0（当前没有活跃请求使用）时才允许被淘汰：

1. 请求结束后，未满块直接释放；满块不立刻清空，而是带着哈希进入空闲队列，后面来的请求仍可命中。
2. 新请求需要显存块而空块不够时，从空闲队列按 LRU 淘汰；同一条历史请求的多个块里，尾块优先被淘汰，因为越靠后的块越不容易被后续请求复用。
3. 物理块一旦被淘汰覆写，它原先的哈希条目必须从索引表里同步删干净，否则后续请求会命中被别人覆盖过的脏 KV。

被驱逐后，原请求再次进来时，前面仍在队列里的块照常命中，后面被淘汰的块重新计算，最终输出应与第一次一致。

## 线上排查思路

线上怀疑缓存没生效或结果异常时，可以按两步查：

先看全局命中率（日志里的 `Prefix cache hit rate`，或 `/metrics` 下的 `prefix_cache_hits / prefix_cache_queries`），再抽单条请求核对 `num_cached_tokens`（Python 侧读 `RequestOutput.num_cached_tokens`，OpenAI 接口开启 `--enable-prompt-tokens-details` 后看 `usage.prompt_tokens_details.cached_tokens`）。预期值是 `共享前缀满块数 × block_size`。

**情况一：命中数低于预期。** 直接打印前后两个请求的 `prompt_token_ids`，找到第一个不一样的 token 位置，它所在的块往后都会 miss。常见诱因包括：

- prompt 开头拼了时间戳、request id 或用户名（变动字段应该放在 prompt 末尾）；
- chat template 不一致，比如多了一个空格、换行或 BOS；
- 分词边界效应，后文改动把前缀末尾的字符合并成了不同的 BPE token；
- 共享前缀不足一个 `block_size`，或者 KV 占用长期接近 100% 导致刚写入就被驱逐；
- LoRA、`cache_salt` 或图片 hash 不同；
- 多副本部署下请求被负载均衡打到了不同机器。

**情况二：命中了，但怀疑输出算错。** 用 `temperature=0` 做一次 miss / hit 对照测试：

```python
from vllm import LLM, SamplingParams

llm = LLM(model="...", enable_prefix_caching=True)
sp = SamplingParams(temperature=0, max_tokens=64, logprobs=5)

llm.reset_prefix_cache()
miss = llm.generate(prompts, sp)  # 第一遍：全量 prefill
hit = llm.generate(prompts, sp)   # 第二遍：走前缀缓存

for a, b in zip(miss, hit):
    assert b.num_cached_tokens > 0
    print(
        b.num_cached_tokens,
        len(b.prompt_token_ids),
        a.outputs[0].token_ids == b.outputs[0].token_ids,
    )
```

需要留意，miss 和 hit 的 prefill 序列长度不同，GPU 浮点归约顺序差异可能导致 logprobs 出现极小抖动；要查逐位一致，可按版本开启 `VLLM_BATCH_INVARIANT=1`，或另起一个 `--no-enable-prefix-caching` 实例对照。怀疑哈希碰撞可切到 `--prefix-caching-hash-algo sha256`，需要看具体块的写入与淘汰轨迹时，可开 `--kv-events-config` 观察 `BlockStored` 和 `BlockRemoved` 事件（具体指标名与参数随 vLLM 版本偶有变动，以所用版本的 `--help` 和 `/metrics` 为准）。
