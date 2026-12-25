# Day 6：流式输出（Streaming + TTFT）与全链路 JSONL 追踪

> **对应代码**：[`day6_stream_agent.py`](../day6_stream_agent.py)（零改动复用 [`day4_tools.py`](../day4_tools.py)）

---

## 一、当日要解决的问题与目标

Day 5 的异步 Agent 已经能并发且抗抖动，但距离真实产品体验和可运维性还差最后两块关键拼图：

1. **长回复“黑屏干等”体验差**：非流式模式下，模型写一段 500 字总结需要 8–10 秒，用户只能面对静止终端干等，体感极慢。
2. **流式模式下的两个协议暗坑**：开启 `stream=True` 后，API 既不会像非流式那样默认返回 `usage`（Token 账单），还会把 `tool_calls` 切成几十个碎片分批推送（多工具并发时还会穿插抵达）。
3. **运行轨迹“关窗即失”**：仅靠终端 `print` 无法做历史排错、延迟分析或批量评测，缺少持久化黑匣子日志。
4. **工具过度触发（Tool Over-triggering）**：实测发现，当用户只是询问“用 400 字左右对比概念”时，如果 System Prompt 只强调“会用工具”，模型可能擅自写文件或调 `run_python` 写正则去数中文字数。

**Day 6 核心目标**：
- 升级 `stream_llm_with_retry()`：实现打字机实时吐字、精确测量 **TTFT（首字延迟）**、按 `index` 分桶拼装流式 `tool_calls` 碎片、并通过 `stream_options` 捕获完整 Token 账单；
- 手写极简可观测追踪器 **`TraceLogger`**，将全链路事件以 JSONL 格式落盘至 `logs/trace_*.jsonl`；
- 在 System Prompt 中加入 **Anti-Over-Tooling（防工具过度触发）** 规则。

---

## 二、当日新增工具、库与核心方法速查表

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `stream=True` + `async for chunk in stream` | API 参数 / 异步迭代 | 实时接收服务器逐包推送的文本或工具碎片，把“黑屏干等 10 秒”变为“半秒出首字” |
| `stream_options={"include_usage": True}` | API 隐藏开关 | 强制服务端在流结束时补发一个带 `chunk.usage` 的末尾账单包 |
| `ttft_ms`（Time To First Token） | 核心性能指标 | 掐表记录从发出请求到收到第一个有效碎片的时间，量化用户真实体感速度 |
| `tool_calls_map: dict[int, dict]` | 流式拼装缓冲区 | 以 `tc_delta.index` 为桶号，将穿插抵达的多工具 JSON 参数碎片逐段拼接还原 |
| `print(..., end="", flush=True)` | 终端实时输出 | 关闭自动换行并强制冲刷输出缓冲，实现真正的打字机逐字显示效果 |
| `TraceLogger`（JSONL 追加落盘） | 自定义可观测组件 | 将 `run_start → llm_step → tool_call → run_summary` 逐行持久化为 JSONL 黑匣子日志 |
| `Anti-Over-Tooling` System Prompt | 提示词约束 | 不仅说明“能用什么工具”，更明确“普通问答不准擅自写文件或为了数字符跑代码” |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 流式数据包（SSE Chunk）完整生命轨迹

```text
[t0 发出请求] stream=True, stream_options={"include_usage": True}
  │
  ├──► 包 1~N（内容或工具碎片）：choices=[Choice(delta=...)] , usage=None
  │      ├─ 若 delta.content 非空：
  │      │    首次到达锁住 ttft_ms -> print(..., end="", flush=True) 实时吐字
  │      │    -> append 进 content_parts（流结束后 "".join() 保留多轮记忆）
  │      └─ 若 delta.tool_calls 非空：
  │           首次到达锁住 ttft_ms -> 按 tc_delta.index 放入 tool_calls_map[idx] 逐段 += 拼接
  │
  └──► 末尾尾巴包（账单包）：choices=[] , usage=Usage(prompt_tokens, completion_tokens)
         ├─ 第一步：先检查 getattr(chunk, "usage", None) 抄走准确 Token 账单
         └─ 第二步：再检查 if not chunk.choices: continue 安全跳过（防止 choices[0] 越界）
```

> **核心顺序铁律**：必须**先抄 `usage`，再 `if not chunk.choices: continue`**。如果写反，末尾账单包因 `choices == []` 会被直接跳过，导致 Token 统计永远为 `0`。

### 2. 流式 `tool_calls` 按 `index` 拼装机制

非流式时 API 一次返回完整的 `arguments='{"query": "LangGraph"}'`；流式时碎片会被拆散推送，且 `id` 与 `name` 通常只在首包发送、后续包为 `None`。当并发调用 2 个工具时，`index=0` 与 `index=1` 的碎片还会交替到达。

因此必须用字典 `tool_calls_map[idx]` 当作“编号快递柜”逐块拼接，并对 `id`、`function.name`、`function.arguments` 做三层判空防御，最后通过 `[tool_calls_map[i] for i in sorted(tool_calls_map)]` 转回 API 要求的有序列表。

### 3. `TraceLogger` 全链路 JSONL 埋点结构

```text
run_start (user_query)
  └─► llm_step (step, ttft_ms, latency_ms, prompt_tokens, completion_tokens, tool_count)
        └─► tool_call (step, tool, args, approved, result_preview)   [每个工具独立一条]
              └─► ...（多步循环）...
                    └─► run_summary (total_steps, total_latency_ms, total_prompt_tokens, total_completion_tokens)
```

选择 **JSONL（每行一条独立 JSON，追加模式 `open("a")` 即写即关）** 而非单个大 JSON 数组的原因在于：**防崩溃丢日志**——即便任务中途断电或抛异常，前面已落盘的每一步记录依然是合法可解析的，不会因缺少末尾 `]` 而整份报废。

---

## 四、核心代码导读

- **[`day6_stream_agent.py`](../day6_stream_agent.py)**：
  - `class TraceLogger`：按时间戳生成 `logs/trace_YYYYMMDD_HHMMSS.jsonl`；`log(event, **fields)` 自动附加毫秒级 ISO 时间戳并以 `ensure_ascii=False` 追加落盘；
  - `stream_llm_with_retry(messages, max_attempts=3) -> dict`：封装流式接包、TTFT 测量、碎片拼装、usage 采集与指数退避重试，统一返回纯字典结构（便于直接入库 `messages` 和 JSON 序列化）；
  - `run_agent(messages, max_steps=10)`：将所有原先按对象点号（`tc.id`）访问的位置统一改为纯字典访问（`tc["id"]`、`tc["function"]["name"]`），并在 4 个生命周期节点写入 `tracer.log(...)`；
  - `main()`：正常回复已在流式过程中实时打印，仅当触发 `answer.startswith("达到最大步数限制")` 时补打兜底提示，避免屏幕重复输出两遍相同回复。

---

## 五、工程避坑与高频 Q&A

### Q1：没有工具调用时，手动拼装的 `assistant_msg` 为什么不能写 `"tool_calls": []`？
OpenAI 与 DeepSeek 接口校验非常严格：当本轮未调用工具时，如果 `assistant` 消息字典里携带了空列表 `"tool_calls": []`，下一轮发回接口会直接报 **`400 Bad Request`**。必须用 `if tool_calls_list:` 判断非空后再挂载该键。

### Q2：对象切纯字典后，最隐蔽的 Bug 通常藏在哪里？
藏在**平时测试很少走到的冷门分支**（例如 HITL 敲 `n` 拒绝的分支）。如果主路径都改成了 `tc["id"]`，却在拒绝分支残留了一句 `tc.id`，平时敲 `y` 测一百遍都正常，一旦有人敲 `n` 立刻 `AttributeError` 崩溃——这也是 Day 7 引入自动化 Mock 单元测试的直接动因。

### Q3：为什么 `tracer.log("tool_call", ...)` 的缩进一旦少 4 个空格就会丢日志？
`tracer.log("tool_call", ...)` 必须缩进在阶段 C 的 `for tc in tool_calls:` 循环内部。如果不小心退到了循环外面，一轮并发调用 3 个工具时只会在循环结束后记录最后一个工具，前 2 个工具的追踪记录会静默丢失。

### Q4：为什么初始化 `tracer = TraceLogger()` 后 `logs/` 目录里还是空的？
`__init__` 只负责拼接好文件路径 `self.filepath`，并不会立刻在硬盘创建空文件；直到第一次真正调用 `tracer.log("run_start", ...)` 打开追加流时，日志文件才会被创建落盘。同时需确保 `.gitignore` 写的是 `logs/`（而非少了 `s` 的 `log/`），避免把本地运行日志提交到仓库。

<details>
<summary>Python 语法补课角：printed_text 标志、列表推导式排序、: dict 注解与 **fields</summary>

1. **`printed_text` 布尔标志的作用**：
   流式打印用 `end=""` 关掉了换行；只有本轮真的往屏幕吐过文字时，流结束才补一个 `print()` 换行，避免纯调工具轮在终端平白多出空行。
2. **`content_parts.append(...)` + `"".join(content_parts)`**：
   Python 字符串不可变，在循环里反复 `text += chunk` 会不断分配新内存拷贝旧内容；先存入列表再一次性 `"".join()` 更高效。
3. **`assistant_msg: dict = {"role": "assistant", "content": full_content}` 的 `: dict`**：
   显式放宽类型推断，避免 IDE 把字典锁定为 `dict[str, str]` 而在下一行塞入列表类型的 `"tool_calls"` 时标黄警告。
4. **`def log(self, event: str, **fields)` 与 `{..., **fields}`**：
   形参里的 `**fields` 负责“把任意关键字参数打包成字典”；字典字面量里的 `**fields` 负责“把字典键值展开合并进去”，两者配合让日志接口高度灵活。
5. **对象 vs 字典对照**：
   Day 5 的 `assistant_msg` 是 SDK 对象（用点号 `tc.id` 取值），Day 6 流式手动拼装的是纯字典（用 `tc["id"]` 取值）；字典天然可直接 `json.dumps()` 落盘或传输。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **全流式统一返回纯字典**：流式响应不再依赖 SDK 专有对象，而是标准化为纯 Python `dict`，使 `messages` 历史、JSONL 日志落盘和后续 Mock 测试的数据结构彻底统一。
- **提示词双向约束**：同时明确“何时用工具”与“何时禁止用工具（Anti-Over-Tooling）”，在不牺牲复杂任务能力的前提下显著减少无效工具调用与延迟。

### 验收清单
- [x] **打字机流式与 TTFT 验证**：提出 400 字左右概念对比问题，观察首字在数百毫秒内开始逐字输出，且不再擅自调用文件或 Python 工具。
- [x] **流式并发多工具拼接验证**：同时搜索 2 个框架并整理对比表，确认流式碎片拼接出的多个 `web_search` 正常并发执行且流式输出完整对比表。
- [x] **JSONL 黑匣子审计验证**：检查 `logs/trace_*.jsonl`，确认每行均为中文可读的合法 JSON，完整包含 `run_start`、`llm_step`、`tool_call` 与 `run_summary` 四类事件。

> **演进衔接（→ Day 7）**：随着代码增长到四百余行，靠人工手测既耗时费钱、又难以覆盖路径越权、死循环、HITL 拒绝和报错自修复等极端分支。Day 7 将搭建基于 `pytest` + `monkeypatch` 的零成本自动化单元测试体系。
