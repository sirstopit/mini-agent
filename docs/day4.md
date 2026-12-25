# Day 4：Python 代码执行器、联网搜索与输出截断保护

> **对应代码**：[`day4_tools.py`](../day4_tools.py) · [`day4_agent.py`](../day4_agent.py)

---

## 一、当日要解决的问题与目标

Day 3 的 Agent 已经能自主多步操作本地记事本，但面对真实研发与分析任务时仍存在 **3 个能力瓶颈与 1 个上下文隐患**：

1. **知识过时与离线局限**：模型无法获取最新技术文档、实时价格或新闻，只能依赖训练截止前的记忆。
2. **算术幻觉与数据处理乏力**：大模型靠概率预测下一个 Token，直接心算复杂统计或数值计算极易出错，也无法生成/分析 CSV 数据。
3. **超长工具输出炸毁上下文**：一旦代码打印数万行结果或读取超大文件，直接塞回 `messages` 会瞬间撑爆上下文窗口、拉高账单，并引发 **Context Rot（上下文腐烂 / 注意力退化）**。
4. **代码执行的审核盲区**：API 返回的 `arguments` 是压缩在一行里的 JSON 字符串，代码中的换行全变成 `\n`，人工根本无法肉眼审核 `run_python` 的安全性。

**Day 4 核心目标**：
- 升级工具箱至 5 个工具：新增 `web_search`（Tavily 实时搜索）与 `run_python`（带超时与编码隔离的 Python 子进程执行器）；
- 落地 Context Engineering 第一招：`truncate_output()` 统一截断超长工具返回；
- 将 HITL 升级为模块级集合常量 `HIGH_RISK_TOOLS`，并为 `run_python` 提供人类可读的格式化代码预览。

---

## 二、当日新增工具、库与核心方法速查表

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `tavily-python` (`TavilyClient`) | 第三方 SDK | 为 AI Agent 优化的联网搜索引擎，返回干净结构化摘要而非杂乱 HTML |
| `subprocess.run()` | 标准库函数 | 启动独立子进程执行 Python 代码，支持工作目录锁定、超时强杀与标准/错误输出捕获 |
| `sys.executable` | 标准库属性 | 获取当前正在运行的 `.venv` 虚拟环境解释器路径，防止子进程误调系统全局 Python |
| `truncate_output()` | 自定义保护函数 | 对读文件、搜网页、跑代码的超长返回值统一截断并附带缩减指引，保护上下文窗口 |
| `Field(default=3, ge=1, le=5)` | Pydantic 边界约束 | 同时在 JSON Schema 与运行时将搜索条数限制在 `1~5`，防止一次拉回过多噪声 |
| `HIGH_RISK_TOOLS` (`set`) | 模块级常量集合 | 统一管理需人工审批的高危工具（`{"write_file", "run_python"}`），$O(1)$ 哈希查找 |
| `json.loads(...).get("code", "")` | 标准库解析 | 将压缩在 JSON 单行字符串里的 `\n` 还原为真实换行，便于人工逐行审核待执行代码 |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 复合 Research + Coding 任务联动链路

以任务 **“上网搜 DeepSeek API 最新定价，再用 Python 算 500 万输入 + 100 万输出的费用，结果写进 `price.md`”** 为例：

```text
[Step 1] 知识缺失 -> 调只读工具 web_search("DeepSeek API 最新定价")
           └─ Tavily 返回结果 -> 清洗为“标题+链接+摘要” -> truncate_output() 截断 -> 自动放行返回

[Step 2] 拒绝心算 -> 调高危工具 run_python(code="...")
           └─ 命中 HIGH_RISK_TOOLS -> json.loads 提取 code 换行预览 -> 人工确认 (y/n)
           └─ 子进程在 workspace/ 下运行（限时 10s, UTF-8）-> 返回“退出码 + stdout + stderr”
           └─ 若代码报错，模型读懂 Traceback 并在下一步自动修 Bug 重跑

[Step 3] 结果落盘 -> 调高危工具 write_file("price.md", "...")
           └─ 命中 HIGH_RISK_TOOLS -> 人工确认 (y/n) -> 安全写入 workspace/price.md

[Step 4] 任务收尾 -> 输出最终总结与成本统计
```

### 2. `run_python` 必须守住的 4 个子进程工程细节

在 Windows + 虚拟环境下调用 `subprocess.run` 极易踩坑，本实现通过 4 项关键配置一次防住：

| 配置项 | 防什么坑 |
| :--- | :--- |
| `[sys.executable, "-c", code]` | 避免写死 `"python"` 调到系统全局解释器导致 `ModuleNotFoundError` |
| `cwd=WORKSPACE_DIR` | 将子进程工作目录锁在 `workspace/`，代码生成的 `data.csv` 自动落在这里，与 `read_file` 无缝打通 |
| `timeout=10` + `except subprocess.TimeoutExpired` | 防止模型写出 `while True: pass` 死循环把整个 Agent 进程永久卡死 |
| `env["PYTHONIOENCODING"] = "utf-8"` + `encoding="utf-8", errors="replace"` | 防止 Windows 控制台默认 GBK 编码在 `print("中文")` 时触发 `UnicodeEncodeError` 乱码崩溃 |

### 3. 为什么 `run_python` 要同时返回“退出码 + `stdout` + `stderr`”？

- `returncode == 0` 代表正常跑完，非 0 代表异常中断；
- `stdout` 携带 `print()` 输出的计算结果；
- `stderr` 携带完整的 Python 异常堆栈（如 `SyntaxError` / `KeyError`）。

把这三者原样回传给模型，相当于给大模型配了一块**终端屏幕**——看到报错后它能在下一轮自主修正代码重新执行，这是 Coding Agent 自我修复闭环的核心机制。

---

## 四、核心代码导读

- **[`day4_tools.py`](../day4_tools.py)**（升级版 5 工具工具箱）：
  - `truncate_output(text, max_chars=3000)`：统一上下文保护阀，**同时包裹 `read_file`、`web_search` 和 `run_python` 的返回值**；
  - `web_search(query, max_results=3)`：调用 Tavily API 并将结果清洗为纯文本摘要；
  - `run_python(code)`：隔离工作目录、强制 UTF-8、10 秒超时强杀并拼接退出码与输出流；
  - `TOOLS_REGISTRY` / `TOOL_SCHEMAS`：扩展注册至 5 个工具，并在工具 `description` 中明确约定使用场景与输出要求（如提醒 `run_python` 需 `print()` 且限时 10 秒）。
- **[`day4_agent.py`](../day4_agent.py)**（带代码预览的 ReAct 调度台）：
  - 顶部常量 `HIGH_RISK_TOOLS = {"write_file", "run_python"}`；
  - HITL 分支中对 `run_python` 先 `json.loads()` 格式化打印代码，再用 `except json.JSONDecodeError` 兜底防止模型输出残缺 JSON 时崩溃；
  - System Prompt 中明确规定：**“凡涉及精确数学计算、统计或数据处理时，请优先调用 `run_python` 计算，不要靠心算”**，用确定性解释器消除算术幻觉。

---

## 五、工程避坑与高频 Q&A

### Q1：为什么 `read_file` 也必须加上 `truncate_output()`？
如果不给 `read_file` 加截断，一旦 Agent 用 `run_python` 往 `workspace/` 写了一个几万行的 `data.csv`，下一轮再调用 `read_file("data.csv")` 时就会把整份大文件原封不动塞进 `messages`，瞬间击穿上下文预算。截断末尾还会主动提示“原始总长度 N 字符，如需查看请缩小范围或筛选后输出”，引导模型用 Python 切片查看前 10 行或汇总统计。

### Q2：`subprocess.run` 配合 `cwd=WORKSPACE_DIR` 是否等于绝对安全沙箱？
**不是！** 这是一个必须清醒认识的安全边界：
- `cwd=WORKSPACE_DIR` 只是把默认相对工作目录设在 `workspace/`，子进程仍然运行在当前宿主机操作系统权限下；如果代码里显式写绝对路径删除文件或发起网络请求，子进程仍有权限执行。
- 因此在本地单机原型阶段，**必须配合 HITL 人工代码预览审批**守住安全防线；在生产多租户环境中，则需要升级为无网络、限 CPU/内存、用完即毁的 **Docker 容器沙箱**。

### Q3：为什么工具 `description` 写得越具体，Agent 准确率越高？
工具 `description` 和 `Field(description=...)` 本质上是**给大模型阅读的 API 接口文档**。在 `run_python` 描述里写明“需要查看的结果请用 `print()` 打印，单次限时 10 秒”，能直接避免模型写完计算却忘了 `print()` 导致空输出，也减少了无谓的重试步数。

<details>
<summary>Python 语法补课角：ge / le 约束、集合 O(1) 查找与 json.loads 容错</summary>

1. **`Field(default=3, ge=1, le=5)`**：
   `ge` 是 *greater than or equal*（$\ge 1$），`le` 是 *less than or equal*（$\le 5$）。Pydantic 既会把它写成 JSON Schema 的 `minimum` / `maximum`，也会在运行时拦截越界参数。
2. **为什么 `HIGH_RISK_TOOLS` 放在文件顶部并用集合 `{...}` 而非列表 `[...]`？**
   提到模块顶部避免每次循环重复创建对象；用集合（`set`）做 `name in HIGH_RISK_TOOLS` 成员判断的时间复杂度为 $O(1)$（哈希查找），且天然去重。
3. **`json.loads(raw).get("code", "")` 的防崩作用**：
   `json.loads` 将 JSON 字符串反序列化为字典并自动把 `\n` 转成真实换行；用 `.get("code", "")` 替代 `["code"]` 可防止缺少 `"code"` 键时抛 `KeyError`。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **确定性工具替代概率心算**：将“规划与写代码”交给 LLM，将“精确计算与统计”交给 Python 解释器，显著降低复杂数值任务的出错率。
- **搜索结果先清洗再入上下文**：不直接把原始网页 HTML 或冗余 JSON 塞给模型，而是抽取精简的“标题 + 链接 + 摘要”并截断，兼顾信息密度与 Token 成本。

### 验收清单
- [x] **综合编程与落盘测试**：生成 100 个随机整数存入 `data.csv`，用 Python 计算均值/中位数/最大值并将结果写入 `report.md`。
- [x] **超时护栏测试**：执行 `while True: pass`，人工放行后 10 秒整优雅返回超时提示，主程序不卡死。
- [x] **联网 + 计算联动测试**：联网检索最新定价并用 Python 算出指定 Token 用量费用，全链路无编码乱码。

> **演进衔接（→ Day 5）**：Day 4 拥有了强大的工具箱，但当模型在同一轮同时发起 3 个 `web_search` 时，同步 `for` 循环只能一个接一个串行排队，耗时翻了 3 倍；同时缺少网络超时与重试机制。Day 5 将引入 `asyncio` 异步并发与生产级指数退避重试。
