# 提示词系统

## 结构

提示词分为两层：

```text
prompts/*.toml
  legacy 兼容模块，按点分路径提供 prompt 文本

kokoro/prompt/templates/
  LifeRuntime 和工具生命周期使用的严格模板文件
  life/
  memory/
  dialogue/
  tools/
  vision/
prompts/skills/*.md
  可被多个模块显式拼入的长技能文档
```

LifeRuntime 的主提示词、上下文压缩、patch 回退、工具选择和记忆生命周期都从 `kokoro/prompt/templates/` 读取。`prompts/*.toml` 仍供旧调用点通过兼容入口读取，不应再新增旧循环专用模块。

入口：

```python
from kokoro.core import prompts
from kokoro.prompt import PromptManager, PromptContext
from kokoro.prompt.contracts import LIFE_TICK_SCENE

prompts.get("dialogue_orchestrator.planner_system")
prompts.format_prompt("character_system.template", name="Alice", user_name="用户")
prompts.skill("inner_continuity")

manager = PromptManager()
messages = manager.render(LIFE_TICK_SCENE, PromptContext(scene=LIFE_TICK_SCENE, values={...}))
```

兼容加载器位于 `kokoro/prompt/legacy.py`；严格模板加载和渲染位于 `kokoro/prompt/`。旧模块的 TOML key 仍可读取，但新的生命循环只走 `PromptManager` 和文件模板。

## TOML 约定

每个 TOML 文件按模块命名，并只放该模块的提示词：

```toml
# Prompt module: life_runtime
# Entry prefix: life_runtime.*

[life_runtime]
# Entry: life_runtime.tick_system
tick_system = '''
...
'''
```

约定：

- 文件名与顶层表名一致，例如 `dialogue_orchestrator.toml` 内使用 `[dialogue_orchestrator]`。
- key 保持稳定，程序只引用 dotted key。
- 每个重要入口前写 `# Entry: module.key` 注释，说明调用入口。
- 多行提示词使用 TOML 的 `'''...'''`，避免转义干扰。
- 程序里只保留变量组装、格式化和调用逻辑；不要写 LLM 身份、输出格式、JSON 约束等提示词正文。

## 主要模块

| 模块 | 用途 |
|---|---|
| `character_system.*` | 角色主 system prompt 与说话节奏校准 |
| `life_runtime.*` | LifeRuntime 主提示词、上下文压缩、patch 回退和 JSON 修复 |
| `inner_stream.*` | 旧 InnerStream 文本更新兼容入口；LifeRuntime 不使用，随旧方法移除 |
| `memory/*`（模板） | 经历沉淀、记忆召回、认知和情绪维护 |
| `dialogue_orchestrator.*` | 一对一对话调度、STT 池判断、回复生成边界 |
| `multi_dialogue_orchestrator.*` | 多角色对话调度与生成边界 |
| `tool_calling.*` / `tool_handlers.*` | 工具能力说明与工具结果解释 |
| `vision.*` / `screen_interest.*` | 屏幕与图像理解 |
| `web_search_impulse.*` | 兼容保留的搜索冲动判断 |
| `deepseek_api.*` | DeepSeek 兼容调用的共享缓存前缀 |

## 设计原则

1. 提示词集中管理：新增 LLM 行为先加模板或 `prompts/<module>.toml`，再在代码里引用 key。
2. 程序只做信息循环：收集上下文、调用 LLM、执行工具、回流结果。
3. 内在叙事流优先：对话、搜索、记忆、观察、主动说话都只是围绕内在叙事流展开的行动能力。
4. JSON 输出要求写在提示词中；代码只启用 `json_mode`、解析和兜底。
5. 技能类长提示放 `prompts/skills/*.md`，由需要的模块显式拼入 system prompt。
6. 旧 `InnerStreamLoop` / `AutonomousStep` 不再启动；`autonomous_step` 专用提示词已移除。`inner_stream.*` 仅作为旧 `InnerStream` 方法兼容保留，LifeRuntime 不使用，不要再为旧循环新增提示词。
