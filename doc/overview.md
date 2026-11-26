# 架构概览

当前主线是 LifeRuntime 生命周期：**信息事件 → 内在叙事流 → 工具行动 → 行动结果 → 信息事件**。详见 [AI 生命体运行架构重构方案](life_runtime_redesign.md)。

## 运行时分层

```text
入口层
  cli.py
      ↓
事件层
  kokoro/core/input_events.py
  统一承载语音、文本、QQ、屏幕、网页、时间、行动结果
      ↓
生命层
  kokoro/life/runtime.py
  信息池、上下文压缩、时间感、inner_stream patch、思考强度
      ↓
工具选择与执行
  kokoro/action/life_runtime.py
  kokoro/action/runtime.py / tools/
  选择并执行说话、搜索、观察、记忆、动作、等待等能力
      ↓
经验回写
  record_input_event() / record_self_action() / memory_events
  将行动开始、结果、失败、沉默和等待写回事件流
```

## 数据流

```text
外部输入或时间心跳
  → InputEventBus / LifeRuntime.submit()
  → InformationPool 合并事件
  → LifeRuntime tick：上下文压缩 + inner_stream patch + action_intent
  → 工具选择层把 action_intent 翻译成 action_plan
  → ActionRuntime 执行工具 prepare / execute / after
  → 结果回到信息池并进入下一次思考
```

语音对话为了低延迟保留快速路径：

```text
用户语音
  ├─ 快速判断是否立刻 say / backchannel / wait
  └─ 同时把事件送入 LifeRuntime，作为经历异步吸收
```

快速路径只是实时性优化，不改变主线：所有说话、沉默和工具结果都必须回写为事件。

## 模块职责

| 模块 | 职责 |
|---|---|
| `kokoro/core/input_events.py` | 统一事件结构、事件总线、事件格式化 |
| `kokoro/life/runtime.py` | LifeRuntime 主循环、信息池、上下文压缩、时间感和工具计划 |
| `kokoro/core/inner_stream.py` | 内在叙事流文本存取和 patch 应用 |
| `kokoro/action/life_runtime.py` | 为 LifeRuntime 装配工具行动边界 |
| `kokoro/action/runtime.py` | 行动执行、并行启动、结果合并和事件回写 |
| `kokoro/action/tools/` | 各工具模块的 spec / prepare / execute / after |
| `kokoro/action/dialogue_orchestrator.py` | 当前一对一语音/文本快速说话路径 |
| `kokoro/core/chat_session.py` | 会话历史、摘要、记忆/认知/情绪维护和事件回写 |
| `kokoro/core/memory_events.py` / `kokoro/memory/` | 经历沉淀和长期检索 |
| `kokoro/core/cognition.py` / `kokoro/core/emotion.py` | 稳定认知和短中期情绪状态 |

## 设计决策

| 决策 | 理由 |
|---|---|
| 内在叙事流是中心 | 没有人说话时系统仍能维持注意、活动和未完成感 |
| 所有行为都能力化 | 说话、沉默、搜索、记忆、表情和等待可以被同一套工具层处理 |
| 思考强度和节奏由 LLM 决定 | 程序不用固定间隔或优先级替代主体判断 |
| 上下文压缩提高密度 | 有限窗口里保留更久、更连续的经历 |
| 工具结果回写事件 | 让工具调用、失败、等待和沉默都能沉淀为经历 |
| 慢工具异步执行 | 识图、搜索、长任务不阻塞当前表达 |
| Python 不解析 inner stream 语义 | 避免把心理文本硬编码成规则 |
| 语音保留快速路径 | 实时对话需要低延迟，但结果仍进入生命循环 |
