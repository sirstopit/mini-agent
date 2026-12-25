# Day 2：Function Calling、工具注册表与路径安全校验

> **对应代码**：[`day2_tools.py`](../day2_tools.py) · [`day2_run.py`](../day2_run.py)

---

## 一、当日要解决的问题与目标

完成 Day 1 后，大模型已经能稳定输出结构化 JSON，但本质上仍是**“关在考场里的纯文本大脑”**——看不到本地目录、读不到文件内容，也无法写入任何结果。一旦让模型操作本地文件系统，又立刻面临三个真实工程问题：

1. **协议对接问题**：如何让大模型知道本地有哪些函数可用、每个函数需要什么参数？
2. **扩展与调度问题**：如果工具越来越多，如何避免写满屏的 `if tool_name == ... elif ...` 和脆弱的手动参数解析？
3. **安全隔离问题**：如果模型被提示词诱导或产生幻觉，传入 `../../.env` 试图读取密钥或改写源码怎么办？

**Day 2 核心目标**：
- 将系统拆分为职责清晰的两层：**工具箱模块（`day2_tools.py`）**与**调度执行模块（`day2_run.py`）**；
- 基于 Pydantic 构建统一的**工具注册表（`TOOLS_REGISTRY`）**与自动 Schema 导出（`TOOL_SCHEMAS`）；
- 实现路径穿越拦截防线（`safe_path`），并跑通一次完整的两轮 Function Calling 闭环。

---

## 二、当日新增工具、库与核心方法速查表

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `pathlib.Path.resolve()` | 标准库方法 | 将相对路径补全为绝对路径并折叠所有 `..`，让路径穿越攻击现出原形 |
| `Path.is_relative_to()` | 标准库方法 | 严格判断规范化后的目标路径是否位于 `WORKSPACE_DIR` 沙箱目录内部 |
| `make_tool_schema()` | 自定义工厂函数 | 自动将 Pydantic 参数类转换为 OpenAI/DeepSeek 协议要求的 `{"type": "function", ...}` 字典 |
| `TOOLS_REGISTRY` / `TOOL_SCHEMAS` | 核心数据结构 | 对内统一绑定 `func + args_model + schema` 实现查表调度；对外导出给 API 的工具菜单 |
| `execute_tool()` | 自定义调度函数 | 统一完成“查表 → Pydantic 参数校验 → `**` 解包调用 → `try/except` 异常转文本兜底” |
| `tools=TOOL_SCHEMAS` | API 参数 | 向大模型声明当前可用的外部工具列表，让模型自主决定直接回复还是下达 `tool_calls` |
| `role="tool"` + `tool_call_id` | 消息协议格式 | 将本地工具执行结果与模型发起的指定 `tc.id` 精确配对并回传给模型 |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 两轮 Function Calling 完整数据流

假设用户提问：**“帮我读一下 `notes.txt`”**，底层严格经历 5 个阶段：

```text
[阶段 0：启动备料]
  day2_run.py 导入 day2_tools.py -> 自动建好 workspace/ 目录 -> 生成 TOOL_SCHEMAS 与 TOOLS_REGISTRY

[阶段 1：第 1 次调 API —— 带着“菜单”问大脑]
  发送 messages = [system, user] + tools=TOOL_SCHEMAS

[阶段 2：大脑决策 —— 嘴答还是动手？]
  模型发现必须读文件 -> 返回 assistant_msg（含 tool_calls: read_file({"filename": "notes.txt"})）

[阶段 3：本地拦截执行 —— 质检 + 保安 + 干活]
  1) messages.append(assistant_msg)                    # 必须先记录模型的工具调用请求
  2) TOOLS_REGISTRY 查表 -> ReadFileArgs 校验参数 -> safe_path() 拦截越权 -> read_file() 读文件
  3) messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

[阶段 4：第 2 次调 API —— 带着工具结果总结回复]
  发送完整 4 条 messages = [system, user, assistant(tool_calls), tool(result)]
  模型读完文件内容，输出最终自然语言回答
```

### 2. 注册表模式如何消除 `if/elif` 分支？

通过 `TOOLS_REGISTRY` 将每个工具的**执行函数本体**、**参数校验类**与**对外 Schema** 收拢到同一张字典表中：

```python
entry = TOOLS_REGISTRY[tool_name]
parsed_args = entry["args_model"].model_validate_json(raw_arguments or "{}")
return entry["func"](**parsed_args.model_dump())
```

即便将来扩展到几十个工具，只需在注册表中新增一项，调度函数 `execute_tool` 一行代码都不用改。

### 3. `safe_path()` 如何挡住路径穿越攻击？

当恶意或错误输入为 `"../.env"` 时：
1. 直接拼接得到 `.../workspace/../.env`（表面上仍以 `workspace` 开头，单纯做字符串前缀判断极易被绕过）；
2. `.resolve()` 将 `..` 彻底折叠，还原出真实绝对路径 `.../mini-agent/.env`；
3. `target.is_relative_to(WORKSPACE_DIR)` 立刻返回 `False`，抛出 `ValueError("安全拦截...")`，由 `execute_tool` 捕获后转为可读拒绝文本返回给模型。

---

## 四、核心代码导读

- **[`day2_tools.py`](../day2_tools.py)**（纯工具箱，零 API 调用）：
  - `safe_path(filename)`：所有文件读写工具的统一入口保安；
  - `ListFilesArgs` / `ReadFileArgs` / `WriteFileArgs`：每个工具的 Pydantic 参数模型（无参工具也显式定义空类 `ListFilesArgs` 以保持接口统一）；
  - `list_files()` / `read_file()` / `write_file()`：统一返回 `str` 供模型消费，读写显式指定 `encoding="utf-8"`；
  - `TOOLS_REGISTRY` & `TOOL_SCHEMAS`：注册表与对外说明书列表。
- **[`day2_run.py`](../day2_run.py)**（单轮调度器）：
  - `execute_tool(tool_name, raw_arguments)`：查表、校验、解包执行与 `try/except` 容错兜底；
  - `run_once(user_query)`：完整演示第 1 轮发起请求、遍历执行 `tool_calls`、严格按协议回填 `messages` 以及第 2 轮总结回复。

---

## 五、工程避坑与高频 Q&A

### Q1：工具的 `description` 和 `Field(description=...)` 分别管什么？
它们面向模型的两个决策层级：
- **工具 `description`（在 `make_tool_schema` 中）**：告诉模型“这个工具能干嘛、什么时候该用它”，决定**选哪个工具**；
- **参数 `Field(description=...)`（在 Pydantic 模型中）**：告诉模型选中工具后**每个参数该怎么填**（例如提醒 `filename` 只需填 `"notes.txt"`，不要带盘符）。

### Q2：如果 `description` 里没写参数名 `filename`，模型怎么知道要传 `filename` 而不是 `file`？
靠两道防线共同保证：
1. **事前契约**：Pydantic 生成的 JSON Schema 会自动把类属性名写进 `"properties": {"filename": ...}` 和 `"required": ["filename"]`，模型直接读字段名而非靠猜；
2. **事后质检**：即便模型抽风传了 `{"file": "notes.txt"}`，`model_validate_json()` 也会立刻抛出 `ValidationError`，经 `try/except` 转成明确报错文本返回给模型（结合 Day 3 循环即可触发自我修正）。

### Q3：为什么无参工具 `list_files` 也要定义一个空的 `class ListFilesArgs(BaseModel): pass`？
为了**调度接口完全统一**。无论工具是 0 个、1 个还是多个参数，都走同一套 `model_json_schema()` 和 `model_validate_json(raw_arguments or "{}")` 逻辑，无需写特殊分支判断。

### Q4：为什么 `execute_tool` 必须用 `try ... except Exception` 捕获异常而不是让异常抛出？
在 Agent 系统中，工具执行失败（参数格式错、文件不存在、路径越权）属于**常态而非致命故障**。捕获异常并把清晰错误文本作为 `role="tool"` 回传给模型，程序不会崩溃，还能让模型理解失败原因并在下一轮调整策略。

<details>
<summary>Python 语法补课角：Pydantic 四个核心方法区分与 ** 字典解包</summary>

1. **Pydantic 四个常用方法对比（以 `ReadFileArgs` 为例）**：
   - `ReadFileArgs.model_json_schema()`：**生成规则图纸**（输出描述字段的字典），用于发给 API；
   - `ReadFileArgs.model_validate_json(raw_str)`：**按规则验货并反序列化**（输入 JSON 字符串，输出 `ReadFileArgs` 实例）；
   - `parsed_args.model_dump()`：**对象转普通 Python 字典**（输出 `{'filename': 'notes.txt'}`），用于 `**` 解包传参；
   - `parsed_args.model_dump_json()`：**对象转 JSON 纯文本字符串**（输出 `'{"filename": "notes.txt"}'`），用于落盘或网络传输。
2. **为什么类还没调用 `model_json_schema()` 就能直接调 `model_validate_json()`？**
   类继承 `BaseModel` 定义完成的那一刻，Pydantic 底层（`pydantic-core`）就已经自动构建好了校验器；`model_json_schema()` 只是按需导出给外部看，并非校验前提。
3. **`return entry["func"](**parsed_args.model_dump())` 拆解**：
   等价于先取出函数本体 `f = entry["func"]`、再把校验后的对象转成字典 `args = parsed_args.model_dump()`、最后用双星号 `**args` 将字典展开为关键字参数 `read_file(filename="notes.txt")` 并调用。
4. **常见拼写与编码细节**：
   - `Path` 判断是否为普通文件的方法是 `p.is_file()`（中间有下划线），而非 `p.isfile()`；
   - Windows 环境下读写文本务必显式指定 `encoding="utf-8"`，避免默认 GBK 编码引发中文乱码或崩溃。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **关注点分离**：`day2_tools.py` 不引入任何 OpenAI 客户端代码，使其可以独立复用并无缝接入后续的 Day 3、Day 4 以及离线单元测试。
- **刻意限制为两轮闭环**：`day2_run.py` 在第 2 轮直接打印回复并结束，用于清晰暴露“多步任务半途而废”的局限——例如任务需要先 `list_files()` 再 `read_file()` 时，第 2 轮模型会再次返回 `tool_calls` 而 `content` 为空，从而自然引出 Day 3 的 ReAct 多步循环。

### 验收清单
- [x] `messages` 追加顺序严格满足：`assistant(tool_calls)` 在前，对应 `tool_call_id` 的 `role="tool"` 在后。
- [x] 尝试读取 `../.env` 时被 `safe_path()` 拦截并返回清晰安全提示，未发生越权读取或程序崩溃。
- [x] 正常提问不需要工具时模型直接文字回复；需要读写 `workspace/` 文件时自动走通两轮调用闭环。

> **演进衔接（→ Day 3）**：Day 2 只能执行单步工具调用。Day 3 将把“思考 → 调工具 → 观察结果”装进受步数上限保护的 ReAct 循环中，同时补齐高危操作人工审批（HITL）、Token 消耗统计与多轮连续记忆。
