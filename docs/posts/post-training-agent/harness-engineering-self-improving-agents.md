---
title: Harness Engineering 与 Agent 自我改进
date: 2026-09-21
description: 以 PenguinHarness 为例，看模型权重之外的项目级评测、状态更新与回滚闭环。
---

# Harness Engineering 与 Agent 自我改进

<div class="gz-meta">2026-09-21 · 后训练与 Agent</div>

Lilian Weng 在 [*Harness Engineering for Self-Improvement*](https://lilianweng.github.io/posts/2026-07-04-harness/) 里提出了一个判断：近期 AI 系统的自我改进，未必先发生在模型权重层，而更可能发生在模型外部的 harness 层。

这里的 harness 指围绕底层模型搭建的整套执行环境，包括系统指令、工具与权限、上下文管理、持久化记忆与文件系统状态、工作流，以及评测集、trace 记录、版本和回滚机制。让一个 Agent 表现变好，不一定需要换模型或微调参数，也可以通过改写这套外围工作系统来实现：它怎么读项目文件、怎么调工具、踩坑后怎么记下规则、怎么判断输出合不合格。从性质上看，这更接近软件工程里的回归测试与配置迭代。

## 以 PenguinHarness 为例

开源项目 [PenguinHarness](https://github.com/Prism-Shadow/penguin-harness) 给出了这种思路的一个具体实现。它宣传 Agent 可以“自我进化”，更准确地说，它做的是项目级的 harness 优化，基本闭环如下：

```text
进入一个项目
  ↓
针对当前项目和目标能力生成 Benchmark
  ↓
运行 Target Agent，拿到 baseline 分数和 trace
  ↓
结合分数与 trace 找出稳定复现的失败模式
  ↓
修改该 Agent 的持久化状态文件
  ↓
在同一 Benchmark、同一模型下复测
  ↓
分数严格高于基线则保留新版本，否则回滚
```

### 项目内 Benchmark

这里的 benchmark 不是通用排行榜，而是针对某个具体项目和能力目标构造的评测目录：

```text
benchmarks/<id>/
├── benchmark_config.toml
├── scoreboard.yaml
└── CASE-xxx/
    ├── statement/README.md   # 给 Target Agent 看的题面
    └── rubric/README.md      # 私有评分标准，Agent 不可见
```

为了对冲模型采样的随机波动，每个 case 默认重复跑多次（常见是 `runs = 3`）；每次运行关联一个 `session_id`，能回溯到完整 trace；`scoreboard.yaml` 按版本记录每次评测结果。

### 优化与保存的对象

优化过程不动底层模型权重，改的是磁盘上的可编辑状态：

```text
agent_state/
├── AGENTS.md                 # 行为规范、项目约束与工作流
├── skills/<skill>/SKILL.md   # 可复用的分步技能
└── system_config.yaml        # 运行参数与版本号
```

按照项目里的优化约束，改动不能把 Case ID、具体标准答案、私有 rubric 或 benchmark 专属常量直接写进 `AGENTS.md` 或 Skill，每次修改都应该能解释成适用于该项目同类任务的通用行为规则。

候选修改复测分数严格高于参考版本时，状态文件会真正落盘，`system_config.yaml` 里的 `version` 递增，`scoreboard.yaml` 追加记录，同时保留 trace 与 snapshot 方便失败回滚。这区别于单次会话里的临时反思，属于持久化的项目 harness 更新。

## 泛化边界在哪

看清楚这套闭环后，harness 的定位也就比较明确了，它不应该被期望跨项目直接外推。两层能力的分工大致如此：

- **通用模型能力**：负责跨项目、跨任务迁移。
- **项目 harness**：服务当前项目的代码结构、规范、工具、数据与验收标准。

进入一个新项目时，沿用上一个项目刷出来的 `AGENTS.md` 和 Skill 通常并不合适，应该重新理解新项目、建对应 benchmark、跑 baseline、看 trace、再迭代更新。跨项目真正可复用的不是某条具体提示词，而是更高层的元流程：怎么设计 benchmark、怎么隔离题面与评分标准、怎么从 trace 里提炼可证伪的改动、怎么把版本和回滚管起来。

## 实践里的几条经验

在日常项目里维护工作型 Agent 时，不一定非要引入整套框架，几条基本做法直接就能用上：

- 项目初期先建一组小而稳的 benchmark，case 从真实踩过的失败模式里挑，少编格式陷阱题；
- 每次只做一个最小、可证伪的改动，改完再复测，避免一次塞进几十条规则分不清谁起了作用；
- 留一部分 held-out case 或持续拿新产生的真实任务 trace 做检验，防止对着固定几道题过度刷榜；
- 把分数、trace 和 `AGENTS.md` / Skill 的版本号绑定在一起，出现退化时能回滚定位。
