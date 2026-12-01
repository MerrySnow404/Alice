# 配置说明

## 配置文件层级

| 文件 | 用途 | 提交 |
|---|---|---|
| `config/*.toml` | 主配置分片，按文件名顺序合并 | 可以 |
| `config.json` | 本地密钥和局部覆盖，与 toml 同结构 | 不可以 |

优先级：`config/*.toml` > `config.json`。toml 中已设置的值不会被 json 覆盖，只填充 toml 中为空的项。

配置加载入口：`kokoro/core/config.py` 中的 `load()`，分片合并逻辑见 `_merge_override()`，本地 fallback 合并逻辑见 `_merge_fallback()`。

---

## 完整配置参考

### 用户身份

```toml
# AI 对用户的称呼。更换后记忆和认知会以新名字重新索引。
user_name = "真冬"
```

### 场景开关

```toml
[scene]
# 是否按多人场景理解说话人（每条消息前标注名字）
multi_enabled = false
# 是否按直播场景理解弹幕/观众输入
live_enabled = false
# 是否按"页面讲解/研究场景"理解当前网页缓存
page_scene_enabled = true
```

三个开关各自独立，可以组合。例如 `multi = true, live = true` = 多人直播。

场景影响 `ChatSession.scene_guidance` 的注入内容，以及调度器的上下文使用策略。

### LLM 路由

```toml
# Ollama 或其他非 DeepSeek 服务地址
llm_url = "http://127.0.0.1:11434"

# 默认对话模型
llm_model = "deepseek-v4.1-flash"

# 主对话生成模型（留空复用 llm_model）
dialogue_model = "deepseek-v4.1-flash"

# DeepSeek/opencode-go API endpoint
deepseek_base_url = "http://127.0.0.1:18778/zen/go/v1"
# 密钥留空时从本地 config.json 的 deepseek_api_key 读取，不写入仓库
deepseek_api_key = ""

# 智谱 CharGLM API 密钥（使用 charglm 模型时需要）
charglm_api_key = ""
```

路由逻辑：
- 模型名以 `deepseek` 开头 → 使用 `deepseek_base_url`（默认本机 opencode-go proxy），密钥从 `config.json` 的 `deepseek_api_key` 读取
- 模型名以 `charglm` 开头 → 使用 `charglm_api_key`，URL 从角色配置或全局 `llm_url`
- 其他 → 使用 `llm_url`，不需要 key

### 对话调度器

```toml
[dialogue]
# 总开关
enabled = true

# planner 模型。留空则回退 impulse.planning_model → impulse_model → llm_model
planning_model = ""

# 打印 planner 决策日志
log_decisions = true

# planner 可见的最近消息数
max_recent_messages = 10

# planner 可见的角色 system prompt 最大字符（截断以节约 token）
max_character_prompt_chars = 900

# planner 可见的角色卡单字段最大字符
max_profile_field_chars = 420

# schedule 动作的最大延迟秒数
max_delay_seconds = 120.0

# 空闲时检查主动搭话的间隔（秒）
idle_context_interval_seconds = 30.0

# 主动搭话时屏幕兴趣度下限
context_idle_min_score = 70.0

# 回复生成时注入的屏幕/网页缓存最大字符数
screen_context_max_chars = 1200
page_context_max_chars = 2500
```

### 多角色调度器

```toml
[multi_dialogue]
planning_model = ""
max_delay_seconds = 120.0
max_auto_followups = 1      # 用户每句话后允许的角色自动续接次数
log_decisions = true
screen_context_max_chars = 1200
page_context_max_chars = 2500
context_idle_min_score = 70.0
```

### TTS 语音合成

```toml
tts_backend = "minimax"     # minimax / cartesia
tts_volume = 1.0            # 0.0 ~ 2.0

# 流式刷新参数
tts_stream_chunk_chars = 28 # 累积多少字符强制刷新 TTS
tts_stream_sentence_min_chars = 8  # 触发句子刷新的最小字符数

# MiniMax 专用
minimax_api_key = ""
minimax_model = "speech-2.8-turbo"
minimax_sample_rate = 32000
minimax_tts_speed = 1.1
minimax_tts_buffer_seconds = 0.3   # 预缓冲秒数，越大越流畅但首音延迟越大
```

### STT 语音识别

```toml
[stt]
enabled = false
stt_model_dir = "models/stt"

# STT 精炼模型（修正同音错字）
stt_refine_model = "qwen2.5:1.5b"

# 精炼模式: separate / inline / none
stt_refine_mode = "inline"

# 端点检测静默时长（秒）
stt_refine_stable_seconds = 0.7

# 重叠分类模型（用户插话时判断打断等级）
overlap_model = "qwen2.5:0.5b"

# TTS 播放期间暂停麦克风（AEC 启用时无效）
stt_pause_during_tts = false

# AEC 漏回声时的文本兜底过滤窗口（秒）
stt_echo_filter_seconds = 45.0

# 回声文本过滤最短字符数
stt_echo_filter_min_chars = 3

# 回声文本过滤相似度阈值，越低越激进
stt_echo_filter_similarity = 0.68
```

`[stt].enabled = false` 表示主动闭麦：CLI 不加载 STT 模型、不打开麦克风，也不会把环境噪音当成用户输入。QQ、内在叙事流、主动搜索和其他输入仍会继续运行。

### QQ 自主参与

```toml
[qq]
group_chat_enabled = true
packet_max_lines = 40
packet_max_age_seconds = 180.0
idle_packet_max_age_seconds = 90.0
batch_quiet_seconds = 1.0
idle_participation_seconds = 30.0
autonomous_participation_enabled = true
absorb_before_decide = false
participation_cooldown_seconds = 8.0
max_message_chars = 260

[qq.image_understanding]
enabled = true
auto_save_stickers = true
save_screenshots = false
save_photos = false
sticker_dir = "data/stickers"
```

`group_chat_enabled = false` 时，QQ 模块只处理私聊；群聊消息会在输入入口被丢弃，不进入内在叙事流，也不会触发后续工具调用。

`absorb_before_decide = false` 时，QQ 消息会先注册到输入事件，再由 QQ 参与判断读取当前 inner stream 和最新环境包快速决定是否回应；内在叙事流随后异步吸收。主动搜索可以继续并行触发，搜索结果回来后再作为输入影响后续内在叙事流。图片和表情包仍会被识别并反馈进内在叙事流，但截图/照片默认不会进入表情包库。

表情包库会保存语义档案，包括画面描述、图中文字、情绪、适用场景、风格、强度和使用说明。QQ 发送表情包前会用当前群聊和内在叙事流做本地关键词初筛，再把较多相关候选交给 LLM 选择。

### 内在叙事流与 LifeRuntime

```toml
[inner_stream]
reset_on_start = true
max_chars = 1200

[inner_stream_search]
enabled = true
base_url = "http://127.0.0.1:58902"
max_results = 5
max_event_chars = 6000
timeout = 45.0
```

`inner_stream` 只保存主体连续文本和注入上限。节奏、上下文吸收、patch 应用和工具选择由 `[life_runtime]` 控制，不再有单独的 InnerStreamLoop 节奏配置。

`inner_stream_search` 是 LifeRuntime 中 `search_web` 工具读取的 daemon 与结果边界配置。

```toml
[life_runtime]
enabled = true
pool_max_events = 512
context_max_chars = 8000
context_compact_min_chars = 600
context_compact_min_events = 4
context_compact_max_wait_seconds = 45.0
context_compact_realtime_max_chars = 1200
context_compact_retry_seconds = 20.0
inline_reply_reflection_quiet_seconds = 6.0
inline_reply_handled_ttl_seconds = 180.0
tick_max_tokens = 640
idle_tick_seconds = 2.0
memory_maintenance_min_pending_events = 8
memory_maintenance_max_wait_seconds = 120.0
memory_maintenance_max_batches = 3
tool_timeout = 45.0

[life_runtime.local_thinking]
enabled = true
primary_model = "deepseek-v4.1-flash"
auxiliary_model = "deepseek-v4.1-flash"
maintenance_concurrency = 1
auxiliary_base_url = ""      # 留空复用 base_url
auxiliary_api_style = ""     # 留空复用 api_style
auxiliary_api_key = ""
```

`life_runtime` 现在是唯一主生命周期入口。完整字段和调试默认值见 `config/16_life_runtime.toml`。
`context_compact_*` 控制小批次上下文压缩：未压缩的 live timeline 达到字符或事件阈值，或者最早未压缩材料已经等待到最长等待时间，才会调用一次压缩；低于阈值时只在这次 tick 的 digest 末尾附上有界的 `[uncompressed live tail]`，不写盘、不消耗材料。0 表示关闭对应触发条件，三个都为 0 时保持每 tick 压缩的行为。超过 `context_max_chars` 的积压按最旧优先分块压缩，剩余材料和并发追加都保留在 live timeline。`context_compact_retry_seconds` 控制压缩失败后的重试间隔。

`auxiliary_model` 留空时跟随实际 `primary_model`，不会再回退到 STT 精炼模型或本地 7B 模型。

`LocalThinking` 按实际上游 endpoint 分两条通道：`foreground` 走 life tick、tool select 和工具 prepare/after，固定只有一个 worker，调用在通道内仍按优先级排序；`maintenance` 走上下文压缩和记忆沉淀，worker 数由 `maintenance_concurrency` 限制（默认 1）。主辅模型即使都指向同一个 OpenCode/DeepSeek 端点，慢的后台调用也只占用维护 worker，不会把前台 worker 占死；同一端点的总并发因此是 `1 + maintenance_concurrency`。`auxiliary_base_url` 等只对非 DeepSeek 的辅助模型生效，用来给维护通道单独指定一个 OpenAI/Ollama 兼容端点；DeepSeek 前缀的模型始终走 DeepSeek 路由。`life_tool_select` 属于前台关键路径：固定用 `primary_model`、走 foreground 通道、优先级 1，不会被维护通道的压缩或记忆调用挡住。`auxiliary_base_url` 指向独立端点且 `auxiliary_api_key` 留空时，维护请求不会收到 Authorization，不会把主端点 key 转发过去；如果 `auxiliary_base_url` 与 `base_url` 相同，则仍复用主 key。

`memory_maintenance_*` 控制周期记忆维护：待处理经验事件达到 `memory_maintenance_min_pending_events`，或最早事件等待到 `memory_maintenance_max_wait_seconds`，或 lifecycle 还有未应用的工作时才会运行；一次最多推进 `memory_maintenance_max_batches` 个经验批次。强制维护仍可通过 `force=True` 绕过累积和等待门槛。

`inline_reply_reflection_quiet_seconds` 控制实时语音内联回复后的静默窗口（默认 6 秒）：语音通道已经直接回答过一句话后，没有新外部输入的 background tick 只做反思，不进入工具选择；窗口内出现的 `self_action` / `action_result` / `time_tick` 事件会继续延长窗口，避免生命流把自己刚说出的回声当成新输入再次行动。设为 0 关闭该窗口。

`inline_reply_handled_ttl_seconds` 控制“这句话已由内联语音路径回答”的标记保留时长（默认 180 秒）：TTL 内同一句语音的重复副本会被丢弃，只由已处理语音组成的 tick 也保持 reflection-only。实际生效值是它和 `inline_reply_reflection_quiet_seconds` 的较大者。

### 回声消除 (AEC)

```toml
[aec]
enabled = true
delay_ms = 50      # 麦克风-扬声器延迟估计
ns_level = 2       # 噪声抑制等级 0-4
auto_reset_on_tts_done = true
```

### 记忆后端

```toml
memory_backend = "mem0"   # none / mem0 / kokoromemo

[mem0.llm]
provider = "ollama"
base_url = "http://127.0.0.1:11434"
model = "qwen2.5:1.5b"

[mem0.embedder]
provider = "ollama"
base_url = "http://127.0.0.1:11434"
model = "bge-m3:latest"
embedding_dims = 1024

[mem0.lifecycle]
importance_mode = "auto"       # auto / always
search_threshold = 0.2
search_top_k = 12
max_memories_per_user = 200
compress_interval = 50
```

记忆数据存储在 `mem0_data/`，不同 embedding 模型使用不同子目录。

### 记忆事件系统

```toml
[memory_events]
enabled = true
eval_interval = 2       # 每 N 轮进行一次事件提取
eval_model = ""          # 留空复用 llm_model
```

### 视觉识图后端

配置在 `config/12_vision_context.toml`。截图分析、`observe_screen` 工具和 QQ 图片理解共用这一组设置。

```toml
# 默认 opencode：复用 DeepSeek 路由（deepseek_base_url + deepseek_api_key）
vision_backend = "opencode"

# opencode 的模型；留空复用 llm_model（当前 deepseek-v4.1-flash）
vision_opencode_model = ""

# 仅 dashscope / ollama 使用
vision_model = "qwen-vl-plus"
vision_api_key = ""

vision_max_pixels = 921600
```

解析顺序（`resolve_vision_route`）：

1. 调用方显式传入 backend / model（如 `[qq.image_understanding].model`）。
2. `vision_backend` / `vision_model` / `vision_opencode_model`。
3. opencode 最终回落到 `llm_model`；dashscope / ollama 回落到各自默认模型。

opencode 后端使用 OpenAI-compatible `messages`，每张图是 `{"type":"image_url","image_url":{"url":"data:image/..."}}` 加一段 text。该路线已用合成图真实验证过随机文字标签、颜色和形状识别。`dashscope` 和 `ollama` 仍可显式选择。

同一张 QQ 图片的"图片理解"和"表情包收藏判断"会复用第一次解析出的 backend/model，不会中途换后端。

### 屏幕监控

```toml
[screen_watch]
enabled = false
watch_interval = 3.0         # 截图分析最小间隔（秒）
interest_threshold = 70.0    # 兴趣度下限 0-100
vision_timeout = 45
```

### Edge 网页缓存

```toml
[edge_page_cache]
enabled = true
interval_seconds = 1.0
devtools_host = "127.0.0.1"
devtools_port = 9222
cache_file = "data/edge_page_cache.json"
max_chars = 12000
```

使用前需用调试端口启动 Edge：

```
msedge.exe --remote-debugging-port=9222 --user-data-dir="%TEMP%\alice-edge-debug"
```

### 立绘覆盖层

```toml
portrait_overlay_host = "127.0.0.1"
portrait_overlay_port = 17352
portrait_decision_interval = 0.0    # 0 = 使用后端默认
portrait_decay_seconds = 60.0       # 无语音后回退到平静表情的等待时间
portrait_model = "deepseek-v4.1-flash"
```

### 工具调用

```toml
[tool_calling]
enabled = true
tools = ["look_at_screen", "search_memory", "get_current_time", "get_current_app", "save_to_memory"]
max_iterations = 5
tool_timeout = 45.0
```

### Bilibili 直播

```toml
[bilibili_live]
enabled = false
room_id = 0
buffer_max_age = 60.0
```

### 云 API 密钥（放 config.json）

```json
{
  "deepseek_api_key": "sk-...",
  "minimax_api_key": "...",
  "charglm_api_key": "...",
  "vision_api_key": "..."
}
```

密钥来源优先级：环境变量 > `config.json` > 空的 `config/*.toml` 占位。
