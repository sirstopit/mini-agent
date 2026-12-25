# Day 8：上下文自动压缩（Context Compaction）与长链路记忆治理

> **对应代码**：[`day8_compact_agent.py`](../day8_compact_agent.py) · [`test/test_compaction.py`](../test/test_compaction.py)

---

## 一、当日要解决的问题与目标

前 7 天搭建的 Agent 在短对话中表现优异，但一旦进入**多轮连续对话**或**多步联网/编程长链路**，因为大模型无状态、每一步都要重发完整 `messages`，会立刻触发 **3 个核心痛点**：

1. **Token 账单滚雪球膨胀**：早期步骤抓回来的数千字网页摘要与代码输出，会在后续每一步里反复重新发送和计费。
2. **上下文腐烂（Context Rot）**：过时信息、历史报错与冗余中间数据堆满上下文后，模型注意力被稀释，指令遵循能力明显下降。
3. **击穿上下文窗口直接报错**：一旦 `messages` 总 Token 超出模型上限，API 会直接拒绝请求。

**Day 8 核心目标**：
- 在不引入任何新第三方依赖的前提下，为 Agent 装上**“自动记忆整理员（Context Compaction）”**：每步调用主模型前自动估算预算，超限时将早期对话与工具执行记录浓缩为高信息密度的结构化工作记忆，同时**原样保留 `system` 提示词与最近几条原始消息**；
- 攻克压缩中的 **3 大工程陷阱**：不劈裂 `assistant(tool_calls)` 与 `role="tool"` 配对、避免连续两条 `role="user"` 撞车、以及通过原地切片同步瘦身外部多轮记忆列表；
- 补齐 `context_compaction` JSONL 追踪埋点与 4 个离线 Mock 单元测试（`test/test_compaction.py`）。

---

## 二、当日新增工具、库与核心方法速查表

> 注：Day 8 **零新增第三方包**，全部基于 Python 标准库与现有 `AsyncOpenAI` 客户端实现。

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `estimate_tokens()` / `estimate_messages_tokens()` | 自定义预算估算器 | 在请求发往 API 前预估整个 `messages`（含正文与 `tool_calls` 参数）的 Token 占用，提前触发压缩 |
| `find_safe_split_index()` | 自定义协议安全切分器 | 将历史切分为“待压缩旧区”和“原样保留近期区”，严格保证切点绝不落在 `role="tool"` 上 |
| `format_messages_for_summary()` | 自定义历史展平器 | 将嵌套协议字典整理为人类/模型易读的纯文本流水账，并对单条工具输出限长（800 字） |
| `compact_messages()` | 自定义压缩主函数 | 复用现有 LLM 静默生成 4 点结构化工作记忆，完成角色对齐、原地替换与 `TraceLogger` 埋点 |
| `messages[:] = new_messages` | Python 切片原地赋值 | 保持原列表对象引用不变，使调用方（`main()`）维护的多轮历史列表同步瘦身 |
| `context_compaction` 事件 | TraceLogger 新事件 | 在 JSONL 日志中持久化压缩前后消息数、估算 Token、摘要预览以及摘要调用自身的真实 Token 消耗 |
| `types.SimpleNamespace` | 标准库测试工具 | 在 `test/test_compaction.py` 中一行构造支持点号访问（`resp.choices[0].message.content` / `resp.usage`）的假 SDK 响应对象 |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 压缩前后的 `messages` 结构演进

整套压缩流水线按 **“称重 → 安全切分 → 展平素材 → 摘要与无损拼装”** 四步运转：

```text
【压缩前（超出 MAX_CONTEXT_TOKENS）】
[0] system (总规矩)
[1] user (第1轮提问)            ─┐
[2] assistant (调 web_search)    │ old_messages = messages[1:split_idx]
[3] tool (3000字搜索摘要)        ├─► 占大头 Token，送入 LLM 浓缩为 ≤300 字结构化摘要
[4] assistant (第1轮总结)       ─┘
===================== split_idx（安全切点，绝不落在 tool 上）=====================
[5] user (第2轮提问)            ─┐
[6] assistant (调 run_python)    ├─► recent_messages = messages[split_idx:]（原样保留）
[7] tool (计算结果)             ─┘

                        ▼ 触发 compact_messages() ▼

【压缩后（体积大幅瘦身，关键事实不失忆）】
[0] system (总规矩，一字不动 -> 保住服务端 Prompt Caching 前缀缓存)
[1] user (【早期自动压缩摘要】含：目标 / 具体数值与文件名 / 报错教训 / 未完成事项)
[2] assistant ("收到，我已掌握摘要...")   ← 仅当 recent_messages[0] 是 user 时自动补入
[3] user (第2轮提问)            ─┐
[4] assistant (调 run_python)    ├─► 近期上下文完整保真，工作不断片
[5] tool (计算结果)             ─┘
```

### 2. 安全切分器 `find_safe_split_index()` 如何防住 `400` 报错？

OpenAI / DeepSeek 协议严格规定：**每条 `role="tool"` 消息前面，必须紧跟着发起它的 `assistant(tool_calls)`**。如果简单粗暴地切 `messages[-4:]`，切点刚好落在某条 `tool` 消息上（或并发多工具产生的连续 `tool` 群中间），就会把 `assistant` 压缩删掉而留下孤立的 `tool` 响应，下次请求立刻触发 `400 Bad Request`。

`find_safe_split_index()` 的核心保护循环极其简洁却滴水不漏：
```python
split_idx = len(messages) - keep_recent
while split_idx > 1 and messages[split_idx].get("role") == "tool":
    split_idx -= 1
```
只要切点碰到 `role="tool"` 就一路往前退，直到对齐到发起这批工具的 `assistant`（或更早的 `user`）开头，保证一组 `assistant(tool_calls) + tool` **要么整组保留，要么整组压缩**。

### 3. 角色交替保护：两种切点情况的优雅处理

因为安全切分已经排除了 `tool`，保留区首条消息 `recent_messages[0]` 只剩两种可能：
- **情况 A（`recent_messages[0]` 为 `assistant`）**：直接拼接得到 `system → user(摘要) → assistant → tool ...`，角色天然交替，无需补位。
- **情况 B（多轮对话中刚好切在新一轮提问前，`recent_messages[0]` 为 `user`）**：若直接拼接会出现 `user(摘要) → user(新一轮提问)` 连续撞车（部分严格交替模型如 `deepseek-reasoner` / Claude 会直接报 `400`）。代码检测到此情况时，自动在 `summary_block` 末尾垫一条极短的 `assistant` 确认语，保持严格 `user → assistant → user` 交替。

*(补充说明：业界处理双 `user` 还有“将摘要与新 `user` 用分隔线合并为一条 `user`”的做法，同样不破坏 `system` 前缀缓存；而直接把摘要塞进 `system` 虽然不会撞车，但每次压缩都会破坏服务端 Prompt Caching，成本更高，因此本实现刻意保持 `messages[0]` 一字不动。)*

---

## 四、核心代码导读

- **[`day8_compact_agent.py`](../day8_compact_agent.py)**：
  - `MAX_CONTEXT_TOKENS = 1500`、`KEEP_RECENT_MESSAGES = 4`：顶部可配置预算阈值（生产可调至 `32000~60000`，本地联调设 `1500` 便于直观观察触发效果）；
  - `estimate_tokens(text)` & `estimate_messages_tokens(messages)`：零依赖中英文混合估算，同时计入 `content` 与 `tool_calls` 参数长度；
  - `find_safe_split_index(messages, keep_recent)`：协议安全边界计算；
  - `format_messages_for_summary(old_messages)`：历史展平与单条工具返回限长；
  - `compact_messages(messages, max_tokens=..., keep_recent=..., tracer=None) -> bool`：
    - 静默调用主模型（不传 `tools`、不开流式、`temperature=0.0`）按 4 点模板生成高密度摘要；
    - 通过 `messages[:] = new_messages` 原地瘦身；
    - 将压缩后上下文估算值（`after_tokens`）与摘要调用自身消耗（`summary_prompt_tokens` / `summary_completion_tokens`）分开记入 `TraceLogger`；
  - `run_agent()`：在每步 `for step` 循环中调用 `stream_llm_with_retry` **之前**执行 `await compact_messages(messages, tracer=tracer)`。
- **[`test/test_compaction.py`](../test/test_compaction.py)**：
  - `test_find_safe_split_index_never_splits_tool_pair`：穷举所有 `keep_recent` 验证永不劈裂并发工具群；
  - `test_compact_messages_skips_when_under_budget`：验证未超预算不触发、不调 API；
  - `test_compact_messages_in_place_and_logs_trace`：验证 `id(messages)` 不变（真原地替换）、`system` 未变、角色序列合法且 JSONL 准确记录摘要 Token；
  - `test_compact_messages_inserts_ack_before_user_turn`：专门验证多轮对话“情况 B”自动补入 `assistant` 确认语。

---

## 五、工程避坑与高频 Q&A

### Q1：`estimate_tokens` 中 `return int(non_ascii * 1.5 + ascii_chars * 0.25) + 1` 为什么要 `+ 1`？
两个工程原因：
1. **防短英文被截成 `0`**：`int()` 是向下截断小数而非四舍五入；对 `"hi"` 而言 `2 * 0.25 = 0.5`，`int(0.5)` 会变成 `0`，但任何非空文本至少占 1 个 Token；
2. **保守预算原则**：估算上下文余量时“宁可多估 1 个、绝不少估”，免去引入 `math.ceil` 也能稳妥覆盖截断尾数。

### Q2：为什么写 `msg.get("content") or ""`，而不是 `msg.get("content", "")`？
大模型发起工具调用时，API 常返回 `{"role": "assistant", "content": None, "tool_calls": [...]}`。注意键 `"content"` **确实存在**，只是值为 `None`：
- `.get("content", "")` 只在**键不存在**时才生效，键存在且值为 `None` 时依然返回 `None`；
- `msg.get("content") or ""` 利用假值兜底，无论键缺失还是值为 `None` 都能稳定得到 `""`。下一行 `msg.get("tool_calls") or []` 同理。

### Q3：压缩后的 `after_tokens` 能不能加上 `resp.usage`？
**不能，这里有两个常见误区**：
1. **类型报错**：`resp.usage` 是 `CompletionUsage` 对象而不是整数，直接与 `int` 相加会触发 `TypeError`；
2. **概念混淆**：`after_tokens` 度量的是**压缩后新上下文的体积**（用来对比 `before_tokens` 看瘦身比例）；摘要请求自身花掉的 `resp.usage.prompt_tokens` 与 `completion_tokens` 属于“压缩成本”，应当单独提取为整数记录进 `tracer.log`。

### Q4：为什么多轮对话中出现“情况 B（保留区以 `user` 开头）”时 `old_messages` 并不为空？
如果是单轮对话只有下标 `[1]` 一条 `user`，`split_idx` 退到 `1` 时会被 `if split_idx <= 1: return False` 直接拦住跳过；而在**第 2 轮、第 3 轮多轮对话**中，切点刚好落在第 2 轮的 `user` 上（例如 `split_idx = 5`），此时 `old_messages = messages[1:5]` 装着完整的第 1 轮对话（完全不为空），而 `recent_messages[0]` 刚好是第 2 轮的 `user`。

### Q5：实操中容易踩到的 2 个 Python 语法坑
1. **定义顺序引发 `NameError`**：Python 在读到 `def compact_messages(..., tracer: TraceLogger | None = None)` 时会立刻求值类型注解，因此 `class TraceLogger:` 必须定义在 `compact_messages` **之前**；
2. **跳过默认参数时必须用关键字传参**：调用 `compact_messages` 时若省略中间的 `max_tokens` 和 `keep_recent`，必须写 **`await compact_messages(messages, tracer=tracer)`**；若漏写 `tracer=` 写成位置参数 `compact_messages(messages, tracer)`，Python 会把 `tracer` 对象误传进第 2 个参数 `max_tokens`，导致 `before_tokens <= max_tokens` 报 `TypeError`。

<details>
<summary>Python 语法补课角：* 列表解包、messages[:] 原地替换、TraceLogger | None 与 is not None</summary>

1. **`new_messages = [system_msg, *summary_block, *recent_messages]` 中的 `*`**：
   列表解包运算符，把小列表的外壳 `[]` 拆掉、把里面的字典平铺进外层大列表（避免嵌套成 `[S, [A, B], [C, D]]` 导致 API 报错）。等价于 `[system_msg] + summary_block + recent_messages`。
2. **为什么必须写 `messages[:] = new_messages` 而非 `messages = new_messages`？**
   `messages = new_messages` 只是让函数内部的局部变量指向了一个新列表，外部 `main()` 手里拿着的还是原来那个未压缩的大列表；切片赋值 `messages[:] = new_messages` 会直接替换原列表对象的全部元素（`id(messages)` 不变），外部历史同步瘦身。
3. **`tracer: TraceLogger | None = None` 与 `if tracer is not None:`**：
   Python 3.10+ 的联合类型写法表示“可传 `TraceLogger` 实例或 `None`”，默认值为 `None`；调用 `.log()` 前用 PEP 8 推荐的 `is not None` 判空，防止未传日志器时对 `None` 调方法报 `AttributeError`。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **滑动保真 + 结构化摘要混合策略**：纯截断丢早期历史会失忆，全量摘要又会丢失当前正在处理的代码与工具细节；保留最近 $K$ 条原始记录 + 浓缩早期历史，在成本、记忆完整度与抗退化之间取得最佳平衡。
- **不改动 `system` 消息**：牺牲一点点“把摘要塞进 system”的写法便利，换取服务端 Prompt Caching（前缀缓存）的持续命中。
- **独立可测设计**：`compact_messages` 支持传入自定义 `max_tokens`、`keep_recent` 与可选 `tracer=None`，使其脱离交互循环也能被 `pytest` 独立高频验证。

### 验收清单
- [x] 连续执行多轮联网搜索与 Python 计算任务（阈值设为 `1500`），终端清晰触发 `[上下文压缩触发]`，后续多步 API 调用无 `400` 报错，且第 3 轮能准确复述第 1、2 轮的关键结论与数字（瘦身不失忆）。
- [x] `logs/trace_*.jsonl` 中完整记录 `"event": "context_compaction"` 及其前后 Token、摘要预览与摘要消耗账单。
- [x] 运行 `pytest -v`，包括 `test/test_compaction.py`（4 个新用例）在内的全量 11 个单元测试全部绿色 `PASSED`。

> **演进衔接（→ Day 9）**：目前核心逻辑集中在单文件脚本中，且交互 `input()` 与 `print()` 与主循环紧耦合。Day 9 将把项目重构为标准的模块化 Python 包（`mini_agent/`）并引入无人值守运行模式，为后续 15 题自动化评测 Benchmark 铺平道路。
