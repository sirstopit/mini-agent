# Day 1：零框架调用大模型与 Pydantic 结构化输出

> **对应代码**：[`day1.py`](../day1.py) · [`day1_structure.py`](../day1_structure.py)

---

## 一、当日要解决的问题与目标

构建 AI Agent 的第一步，是把大模型当作一个**可控的软件系统组件**来调用，而不是在网页聊天框里手工对话。传统直接调用大模型存在两个核心痛点：

1. **输出不可控（自由文本难解析）**：大模型默认返回一段自然语言，每次措辞、标点、换行都可能变化，下游程序无法稳定提取字段（如任务目标、步骤列表、难度等级）。
2. **缺少基础可观测性与凭据隔离**：裸写 API Key 容易随代码泄漏；不记录延迟与 Token 消耗，就无法评估后续每一步架构升级带来的性能与成本变化。

**Day 1 核心目标**：
- 不依赖任何重型框架，使用标准 OpenAI 兼容协议直连 DeepSeek API，建立**环境变量隔离 + 延迟/Token 统计**的最小工程规范；
- 掌握 **Structured Outputs（结构化输出）**：使用 `Pydantic v2` 定义数据契约，自动生成 JSON Schema 约束模型输出，并在代码侧完成强类型校验与反序列化。

---

## 二、当日新增工具、库与核心方法速查表

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `openai.OpenAI` | 第三方 SDK | 通过统一的 OpenAI 兼容协议调用 DeepSeek 等大模型接口，后续切换模型厂商无需重写调用代码 |
| `python-dotenv` (`load_dotenv`) | 第三方库 | 从本地 `.env` 文件加载 API Key 与接口地址，防止敏感凭据硬编码进源码或泄漏到 Git 仓库 |
| `time.perf_counter()` | 标准库函数 | 单调高精度计时器，精准测量每次 LLM API 请求的端到端延迟（毫秒级） |
| `pydantic.BaseModel` / `Field` | 第三方库 | 声明严格的数据结构契约与字段说明，同时承担“对外生成规则图纸”和“对内执行数据质检”双重职责 |
| `typing.Literal[...]` | 标准库类型 | 强制限制字段只能从指定枚举值中选取（如 `"easy" \| "medium" \| "hard"`），杜绝模型自由发挥 |
| `cls.model_json_schema()` | Pydantic 类方法 | 自动把 Python 类翻译为标准 JSON Schema 字典，作为规则说明书注入 System Prompt |
| `cls.model_validate_json()` | Pydantic 类方法 | 将模型返回的原始 JSON 字符串校验并反序列化为强类型 Python 对象，非法结构立刻报错拦截 |
| `json.dumps(..., ensure_ascii=False)` | 标准库函数 | 将 Schema 字典序列化为纯文本 JSON 字符串；关闭 ASCII 转义让中文保持可读且更省 Token |
| `response_format={"type": "json_object"}` | API 参数 | 强制模型在解码阶段只输出合法 JSON 对象，避免夹杂多余开场白或 Markdown 代码块 |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 为什么不能只靠 Prompt“口头要求”输出 JSON？

仅靠自然语言提示词要求“请输出 JSON”，模型仍可能附带 `"好的，以下是 JSON：```json ...```"` 或漏掉字段。可靠的工程做法是构建**“事前约束 + 事后质检”双层闭环**：

```text
[定义契约] class TaskPlan(BaseModel)
     │
     ├──(事前约束)──► TaskPlan.model_json_schema()
     │                   └─► json.dumps(..., ensure_ascii=False) 塞入 System Prompt
     │                   └─► 配合 response_format={"type": "json_object"} + temperature=0.0
     ▼
[调用 LLM] DeepSeek 返回原始 JSON 字符串 raw_json
     │
     ├──(事后质检)──► TaskPlan.model_validate_json(raw_json)
     │                   ├─ 校验通过 ─► 得到强类型对象 plan (plan.goal / plan.steps / plan.difficulty)
     │                   └─ 校验失败 ─► 立即抛出 ValidationError，阻断脏数据流入下游逻辑
     ▼
[下游业务代码安全使用强类型字段]
```

### 2. `model_json_schema()` 与 `ensure_ascii=False` 内部发生了什么？

调用 `TaskPlan.model_json_schema()` 时，Pydantic 会自动扫描类中的字段名、类型标注、`Literal` 枚举范围以及 `Field(description=...)`，输出如下标准 JSON Schema 字典：

```json
{
  "properties": {
    "goal": {"description": "用户想达成的核心目标", "type": "string"},
    "steps": {"description": "按顺序拆解后的3到5个具体执行步骤", "items": {"type": "string"}, "type": "array"},
    "difficulty": {"description": "任务难度", "enum": ["easy", "medium", "hard"], "type": "string"},
    "tools_needed": {"description": "判断完成任务需要哪些外部工具", "items": {"type": "string"}, "type": "array"}
  },
  "required": ["goal", "steps", "difficulty", "tools_needed"],
  "type": "object"
}
```

再用 `json.dumps(..., ensure_ascii=False)` 转为文本发给模型：
- 若不加 `ensure_ascii=False`，Python 默认会把中文转义为 `\u7528\u6237...`，既难读又浪费大量 Token；
- 加上 `ensure_ascii=False` 后保留原始中文，模型理解更准确、Token 成本更低。

---

## 四、核心代码导读

- **[`day1.py`](../day1.py)**（最小 API 调用与观测）：
  - `load_dotenv()` + `os.getenv(...)`：加载环境变量并初始化 `OpenAI` 客户端；
  - `client.chat.completions.create(...)`：发起一次基础对话并设置低温 `temperature=0.2`；
  - 读取 `response.usage.prompt_tokens / completion_tokens` 与 `response.model_dump_json(indent=2)`，建立对 API 响应协议的直观认知。
- **[`day1_structure.py`](../day1_structure.py)**（结构化任务规划器）：
  - `class TaskPlan(BaseModel)`：定义包含 `goal`、`steps`、`difficulty`、`tools_needed` 的强类型模型；
  - `make_plan(user_request: str) -> TaskPlan`：组合 JSON Schema 提示词、开启 `json_object` 模式与 `temperature=0.0`，最终用 `TaskPlan.model_validate_json(raw_json)` 完成强类型落袋。

---

## 五、工程避坑与高频 Q&A

### Q1：开启 `response_format={"type": "json_object"}` 时为什么有时会报 `400`？
DeepSeek 与 OpenAI 协议均有明确规定：启用 `json_object` 模式时，**`messages`（通常是 System Prompt）中必须明确出现 `"JSON"` 字样**，否则服务端会拒绝请求。如果漏写，会直接返回 `400 Bad Request`。

### Q2：结构化输出和后续 Agent 场景里，为什么 `temperature` 要设成 `0.0`？
`temperature` 控制采样分布的平滑程度（$\text{Softmax}(z_i / T)$）。温度高时随机性强，适合创意写作；温度设为 `0.0` 时模型稳定选择最高概率 Token，极大降低 JSON 语法损坏、字段名拼错或枚举越界的概率。

### Q3：`Literal["easy", "medium", "hard"]` 的实际工程价值是什么？
如果不加 `Literal` 只写 `difficulty: str`，模型可能在不同请求里分别返回 `"中等"`、`"Medium"`、`"中级"`，导致下游 `if plan.difficulty == "medium":` 频繁失效。用 `Literal` 会在 JSON Schema 中自动生成 `"enum"` 约束，并在反序列化阶段强制校验。

<details>
<summary>Python 语法补课角：time.perf_counter()、os.getenv() 与 Pydantic 响应对象</summary>

1. **为什么测耗时用 `time.perf_counter()` 而不是 `time.time()`？**
   `time.time()` 受系统校时影响可能回跳；`time.perf_counter()` 是单调递增的高精度时钟，专门用于测量代码段执行时间。
2. **`os.getenv("DEEPSEEK_MODEL", "deepseek-chat")` 第二个参数有什么用？**
   表示默认值：如果 `.env` 中未配置 `DEEPSEEK_MODEL`，自动回退到 `"deepseek-chat"`，避免拿到 `None`。
3. **`response.model_dump_json(indent=2)` 为什么能直接调用？**
   OpenAI Python SDK 的响应对象底层本身也是基于 Pydantic `BaseModel` 实现的，因此天然自带 `.model_dump()` 与 `.model_dump_json()` 序列化方法。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **零框架起步**：直接操作原生 SDK 而非直接引入高层链式封装，目的是彻底看清 HTTP 请求参数、响应结构与 Token 计费方式，避免在调试复杂 Agent 时陷入黑盒。
- **契约前置**：用 Pydantic 将“文档（Schema）”与“运行时校验（Validator）”合二为一，避免手写 JSON Schema 字符串与解析代码不同步。

### 验收清单
- [x] `.env` 已加入 `.gitignore`，仅提交不含真实密钥的 `.env.example`。
- [x] 运行 `python day1.py` 可正常输出回复文本、耗时（ms）、输入/输出 Token 与完整 JSON 响应。
- [x] 运行 `python day1_structure.py` 输入任意任务需求，能稳定输出合法 JSON 并通过 `TaskPlan.model_validate_json()` 校验打印强类型属性。

> **演进衔接（→ Day 2）**：Day 1 驯服了大模型的“大脑”（输出可控结构），但它仍无法触碰本地文件或外部世界。Day 2 将基于这套 Pydantic 契约机制，为大模型装上可安全执行本地文件操作的“手和脚”（Function Calling）。
