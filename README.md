# Alice Chat

Alice Chat 是一个以内在叙事流为核心的本地化 AI 生命体实验框架。它把语音、QQ、屏幕、网页、时间流逝、工具结果和自身行动都视为信息事件，再由内在叙事流驱动说话、沉默、观察、搜索、记忆、表情和任务等行动能力。

对外统一入口是 `cli.py`，运行形态通过 `--output-mode` 切换：

- `full`（默认）：完整生命体，包含 STT、TTS、立绘、字幕、屏幕/网页上下文、多人对话和长期记忆
- `text`：轻量文本模式，适合调试提示词、人格、记忆和多角色调度
- `life-debug`：LifeRuntime trace 调试
- `tui`：终端 UI，用于查看和操控生命体运行

## 快速开始（Windows 双击）

双击项目根目录的 `start_tui.bat`，默认打开 TUI 的角色选择向导（角色页 `characters`），而不是直接以固定角色进入。页眉里的“角色”只是当前所选角色，不代表运行时已经启动。

1. 首页就是角色选择向导；用 `j` / `k`（或 `↑` / `↓`）选中角色。当前角色会高亮显示。
2. 按 `Enter` 选择角色并打开启动确认；按 `y` 才会启动。启动成功后自动进入运行时页，不需要再找启动按钮。
3. 也可按 `s` 或输入 `:start`，为当前高亮角色打开同一个启动确认。运行时页可按 `x` 或输入 `:stop` 停止。

取消启动：确认提示出现后，只有 `y` 会真正启动；按其他任意键（包括 `Esc`）即取消，留在角色页，不会产生运行时子进程。

启动影响：选中角色和浏览页面不会启动运行时子进程，也不会改写角色状态。确认启动后，TUI 通过固定入口 `cli.py` 启动一个真实 LifeRuntime 子进程，默认参数为 `--output-mode full --no-stt --no-tts --no-portrait --no-screen-watch --debug-input`。该子进程会读写角色状态（如 `inner_stream`、长期记忆），并可能连接配置中已启用的外部服务（LLM、QQ、直播等）；语音和立绘默认关闭。按 `q` 退出 TUI 时，由本 TUI 启动的子进程会一并停止。

`start_tui.bat` 的可选参数依次是角色 id 和初始页面，省略时进入向导：

```bat
start_tui.bat                 :: 角色选择向导（默认）
start_tui.bat lerwa           :: 预选 lerwa，仍从角色页开始
start_tui.bat lerwa runtime   :: 指定角色和初始页面
start_tui.bat "" runtime      :: 只指定页面
```

等价的手动命令仍然由 `cli.py` 提供，例如 `python cli.py --tui -c lerwa --tui-page runtime`；脚本只负责传参，不维护独立运行时。如果找不到 Python 3.11+，双击后会打印安装提示并暂停窗口，不会闪退到看不见错误。

## 当前状态

当前主线实现已经切到以下方案：

- 记忆后端：`mem0`
- 记忆 embedding：`Ollama + bge-m3:latest`
- 记忆数据目录：项目根目录 `mem0_data/`
- 稠密检索：启用
- BM25 稀疏检索：关闭
- 多角色语音输入：支持
- 随机 MC 页面场景：支持

## 环境要求

- Windows
- Python 3.11+
- 一个可用的 LLM 服务：
  - 本地 `Ollama`
  - 或 DeepSeek 兼容接口

## 安装

常用依赖：

```bash
pip install requests numpy websockets pywin32 pillow
pip install sherpa-onnx sounddevice
pip install PySide6
pip install mem0ai
pip install cartesia
```

如果启用 `memory_backend = "mem0"`，还需要本地 `Ollama` 和 embedding 模型：

```bash
ollama pull bge-m3:latest
```

## 最小配置

`config/*.toml`：

```toml
# deepseek* 模型走 deepseek_base_url（opencode-go proxy）；llm_url 只服务非 DeepSeek 模型
llm_url = "http://127.0.0.1:11434"
llm_model = "deepseek-v4.1-flash"
deepseek_base_url = "http://127.0.0.1:18778/zen/go/v1"
memory_backend = "mem0"
tts_backend = "minimax"
tts_volume = 1.0
```

本地私密密钥放 `config.json`：

```json
{
  "deepseek_api_key": "sk-...",
  "minimax_api_key": "...",
  "cartesia_api_key": "...",
  "vision_api_key": "..."
}
```

## 运行

完整生命体（`full`，默认）：

```bash
python cli.py
python cli.py --character penglai
python cli.py --no-tts
python cli.py --no-portrait
python cli.py --list-devices
```

文本模式（`--output-mode text`）：

```bash
python cli.py --output-mode text -c alice
python cli.py --output-mode text -c alice --no-memory --no-store --no-cognition
python cli.py --output-mode text -c alice --read-only-tools
```

多角色模式（`--multi`；`run_multi.py` 为兼容转发）：

```bash
python cli.py --multi alice,penglai --watch --topic "我们一起随便聊聊吧"
```

记忆查看器：

```bash
python memory_viewer.py
```

## 终端 UI（TUI）

首次使用推荐双击 `start_tui.bat`（见上方快速开始），它默认打开角色选择页。手动启动：

```bash
python cli.py --tui -c lerwa
python cli.py --tui --tui-page characters
python cli.py --output-mode tui -c alice
```

TUI 是生命体的查看和操控界面，不是第二个运行时。它要求交互式终端（stdin 和 stdout 都是 TTY）；非交互环境会打印 `[tui] Interactive terminal required; use --output-mode text for piped or scripted runs.` 后直接退出。终端过小或缺少 ANSI 支持时，自动退化为逐行 `tui>` 模式；此时键盘快捷键不可用，改用 `:help`、`:start` 等命令操作。

### 八页用途

| 键 | 页面 | 用途 |
|---|---|---|
| 1 | 仪表盘 | 角色数、运行时状态/PID、记忆统计、配置/工具/日志数量、最新 debug run |
| 2 | 角色 | 列出角色公开摘要和 config/memory/portrait 资源标记；不显示私有提示词 |
| 3 | 运行时 | 查看运行状态、PID、返回码、输出模式、启停时间、日志路径；`s` 启动、`x` 停止；`:speech <文本>`（`:说`）模拟语音输入 |
| 4 | 配置 | 只读查看合并后的 `config/*.toml`，密钥脱敏；`config.json` 只显示是否存在 |
| 5 | 记忆 | 只读查看当前角色的记忆统计、列表和搜索摘要 |
| 6 | 事件/日志 | 查看 debug run 的事件流，或 `logs/*.log` 尾部；`l` 切换，`f` 过滤 |
| 7 | 工具 | 只读查看工具 manifest 清单、动作和默认启用状态；不执行工具 |
| 8 | 帮助 | 快捷键、命令和安全边界 |

### 键盘与命令

- `1`-`8` 切页；`Tab`、`←`/`→` 循环切页
- `j`/`k` 或 `↑`/`↓` 滚动（角色页为移动选择）；`PgUp`/`PgDn` 翻页；`Home`/`End` 首尾
- `Enter` 在角色页选中角色并弹出启动确认；按 `y` 启动，其他键取消；`s` 也可为当前角色请求启动；`r` 刷新（默认每 4 秒自动刷新）
- `l` 在事件页切换日志/事件视图；`f` 循环过滤级别（全部/info/warning/error）
- `s` 启动运行时、`x` 停止运行时（均在运行时页，需要按 `y` 确认）
- `:` 打开命令行；`/` 直接进入记忆搜索；`q` 或 `Ctrl+C` 退出
- 常用命令：`:dashboard` `:characters` `:runtime` `:config` `:memory [关键词]` `:events [级别]` `:logs` `:tools` `:help`
- 其他命令：`:select <角色>` `:start` `:stop` `:refresh` `:quit` `:run <id>` `:stream <name>` `:log <name>` `:query <关键词>` `:filter <级别>` `:speech <文本>`（中文别名 `:说 <文本>`）
- 语音模拟：运行时子进程启动后，`:speech <文本>` 把一段文本当作语音识别（STT）转写递交，先显示确认；确认后文本按既有语音输入语义进入 LifeRuntime，并触发已有的语音实时回复通道。回复内容仍由角色自行决定，行动可能使用 config 中已配置的外部服务（LLM/TTS 等）。TUI 不接麦克风、不播放语音、不直接调用这些服务，仅向本 TUI 启动的子进程递交本地 debug_input。运行角色与所选角色不一致或子进程未运行时会被拦截。

### 启动真实运行时的含义

只有在确认启动（运行时页按 `s`，或任意页输入 `:start`）时，TUI 才会通过 `cli.py` 启动一个独立的真实运行时子进程，默认参数为：

```bash
python cli.py --output-mode full -c <角色> --no-stt --no-tts --no-portrait --no-screen-watch --debug-input
```

这个子进程按正常生命周期运行，会读写角色状态（如 `inner_stream`、记忆），并使用配置中已启用的远程服务（例如 DeepSeek LLM）。区别在于：

- 浏览页面不会改写角色或记忆，也不启动远程服务。`:set <配置键> <TOML 值>` 经确认后将白名单配置合并到 `config/99_tui_overrides.toml`，重启运行时后生效。`:turn <文本>`、`:event <文本>` 可向本控制台启动的运行时提供调试输入；`:speech <文本>`（别名 `:说`）模拟一段 STT 识别转写，确认后进入现有语音输入/实时回复通道；`:state` 请求状态，`:outbox` 查看回执，`:cancel` 请求取消当前回复。
- `:speech` 只是本地语音输入模拟，不接通麦克风，也不绕过现有语音输入功能：文本以 `speech` 模式递交，由运行时按 STT event 语义进入生命流并触发现有即时回复通道。回复由角色自行决定，可能触发工具或使用已配置的外部服务；TUI 自身不调用 LLM/TTS/QQ，也不发送网络消息。
- `--tui-page help` 可直接打开帮助。需要逐行输入或使用管道时，显式指定 `python cli.py --tui --tui-plain`。
- 真正“写角色”和“调用已配置远程服务”的是确认启动后的运行时子进程，不是 TUI 页面。
- 可通过运行时页的日志路径和事件/日志页观察该子进程。

### 安全边界与退出

- 不执行 shell 或任意命令；`!` 开头及 shell/发送类命令会被拒绝。
- 服务调用统一经过 `kokoro.tui.services`，路径限制在项目目录内，输出有截断。
- 配置页隐藏 API key/token/密码；角色页不显示完整私有提示词；记忆以只读方式打开。
- `q` 或 `Ctrl+C` 退出并恢复终端。若运行时由本 TUI 启动，退出时会先停止该子进程；由其他方式启动的运行时不受影响。

## 目录说明

```text
characters/      角色数据
doc/             文档
prompts/         TOML ???? prompts/skills ????
kokoro/core/     生命周期核心：事件与内在叙事流
kokoro/action/   行动模型、行动批次与行动运行时
kokoro/tui/      终端 UI：只读服务层与 TUI 前端
kokoro/          包根目录：core、action、life、tui 等
mem0_data/       本地长期记忆数据
logs/            CLI 日志
config/*.toml    按功能分片的主配置
config.json      本地密钥覆盖
```

## 主要能力

- 内在叙事流驱动的持续状态
- 单角色 / 多角色对话
- 语音输入 / 语音输出
- AEC 回声消除
- 屏幕上下文 / Edge 网页缓存
- 行动能力：说话、沉默、搜索、观察、记忆、认知更新、QQ 行动、VTS 表达
- 随机 MC 页面讲解
- 长期记忆 / 认知 / 情绪
- 立绘与字幕叠加层
- Bilibili 直播弹幕接入

## 记忆后端说明

当前推荐方案：

- `mem0.llm.provider = "ollama"`
- `mem0.embedder.provider = "ollama"`
- `mem0.embedder.model = "bge-m3:latest"`

记忆目录结构：

- 根目录固定为 `mem0_data/`
- 不同 embedding 模型使用不同子目录
- 每个子目录包含：
  - 本地 qdrant 数据
  - `history.db`

## 文档入口

核心设计：

- [生命周期架构](doc/lifecycle.md) — 信息事件、内在叙事流、行动能力和结果回流
- [架构概览](doc/overview.md) — 当前模块如何落到生命周期架构上
- [内在叙事流](doc/inner_stream.md) — 连续主体状态和 patch 更新
- [行动能力与工具](doc/user_commands.md) — 说话、沉默、搜索、观察、记忆等能力化
- [自主系统 Roadmap](doc/autonomous_roadmap.md) — 历史重构路线记录

模块参考：

- [快速开始](doc/quickstart.md) / [配置说明](doc/config.md)
- [角色系统](doc/character.md) / [会话层](doc/chat_session.md) / [提示词系统](doc/prompts.md)
- [对话调度器](doc/dialogue_orchestrator.md) / [多角色调度器](doc/multi_dialogue_orchestrator.md)
- [STT](doc/stt.md) / [TTS](doc/tts.md) / [对话输入层](doc/conversation.md)
- [记忆系统](doc/memory.md) / [认知指南](doc/cognition_iteration_guide.md) / [情绪指南](doc/emotion_iteration_guide.md)
- [屏幕兴趣度](doc/screen_interest.md) / [Edge 页面缓存](doc/edge_page_cache.md) / [Bilibili 直播](doc/bilibili_live.md)
- [立绘](doc/portrait.md) / [字幕](doc/subtitle.md) / [VTS 集成](doc/vts_integration_plan.md)

## 注意

- 不要提交真实 API key
- `config/*.toml` 可提交，`config.json` 仅本地使用
- Windows 非 UTF-8 控制台可能把中文显示成 `?`；优先使用浏览器或 UTF-8 输出查看中文内容
- `text_cli.py` 的文件工具只允许访问项目目录内文件
