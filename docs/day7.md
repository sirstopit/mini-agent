# Day 7：pytest 零成本 Mock 自动化单元测试

> **对应代码**：[`pytest.ini`](../pytest.ini) · [`test/test_tools.py`](../test/test_tools.py) · [`test/test_agent.py`](../test/test_agent.py)

---

## 一、当日要解决的问题与目标

到 Day 6 为止，`mini-agent` 已经具备工具隔离、ReAct 循环、异步并发、流式输出和日志追踪。但只靠人工在终端手测存在 **4 个难以回避的工程痛点**：

1. **回归测试慢、贵、易漏测**：每次改几行代码都要手动提问、消耗真实 DeepSeek / Tavily API 费用，且很难把所有边界场景重新测一遍。
2. **异步主循环难以直接驱动**：`run_agent` 是 `async def` 异步协程，普通同步测试脚本无法直接 `await`。
3. **测试污染本地目录**：直接跑测试会把临时垃圾文件写进真实的 `workspace/`，也会往真实的 `logs/` 塞满测试日志。
4. **极端故障分支无法稳定复现**：真实大模型并不总是配合触发“陷入死循环”、“请求危险写入”、“传错参数或读不存在文件”，而且 HITL 的 `input()` 会卡住自动化流程等待人工敲键盘。

**Day 7 核心目标**：
- 搭建基于 `pytest` + `pytest-asyncio` 的自动化测试基础设施（[`pytest.ini`](../pytest.ini)）；
- 使用 `tmp_path` + `monkeypatch` 实现**零 API 费用、离线、毫秒级跑完、零目录污染**的单元测试套件；
- 全面覆盖两层核心契约：**工具层安全与容错（`test_tools.py`）** + **Agent 主循环边界与 HITL 闭环（`test_agent.py`）**。

---

## 二、当日新增工具、库与核心方法速查表

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `pytest` | 测试框架 | 自动发现 `test_*.py` 与 `test_*()` 并执行 `assert` 断言，输出清晰测试报告 |
| `pytest-asyncio` | pytest 插件 | 让 `async def test_xxx()` 异步测试函数直接原生运行，无需手写 `asyncio.run` |
| `pytest.ini` (`asyncio_mode=auto`, `pythonpath=.`) | 配置文件 | 自动启用异步模式，并将项目根目录加入导包路径，解决子目录 `test/` 导包报 `ModuleNotFoundError` |
| `tmp_path` | pytest 内置 Fixture | 为每个测试函数自动创建独立的一次性临时文件夹（测完自动清理），彻底隔离真实硬盘目录 |
| `monkeypatch.setattr(...)` | pytest 内置 Fixture | 在单个测试函数运行期间临时替换模块变量、联网函数或 `builtins.input`，函数结束自动复原源码零改动 |
| `with pytest.raises(Exc, match=...)` | 异常断言上下文 | 验证安全防线（如 `safe_path("../.env")`）是否确实按预期抛出了指定异常与提示文本 |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 如何零成本、100% 确定性地测试“非确定性”的大模型 Agent？

核心工程思想是**依赖替换（Mocking）**：保持 `run_agent`、`execute_tool`、HITL 与 `TraceLogger` 源码一字不动，仅在测试运行期通过 `monkeypatch` 替换掉外部不稳定边界：

```text
真实运行路径：
  run_agent() ──► stream_llm_with_retry() ──► [真实 DeepSeek 网络 API（慢/花钱/随机）]
              ──► input()                  ──► [终端键盘等待人工输入]
              ──► WORKSPACE_DIR / LOGS_DIR ──► [项目真实 workspace/ 与 logs/]

pytest Mock 测试路径（0 元、离线、< 1 秒）：
  run_agent() ──► monkeypatch ─► fake_llm()（按剧本精准扮演：死循环 / 高危写入 / 调错文件）
              ──► monkeypatch ─► lambda _: "n"（全自动模拟人工敲 n 拒绝）
              ──► monkeypatch ─► tmp_path（一次性隔离沙箱，测完即焚）
```

### 2. 7 个测试用例构成的“工程质检线”

| 文件 | 测试函数 | 验证的核心契约 |
| :--- | :--- | :--- |
| `test_tools.py` | `test_safe_path_blocks_traversal` | `../.env` 与 `../../Windows/...` 越权路径必抛 `ValueError("安全拦截")` |
| `test_tools.py` | `test_write_and_read_file` | 临时沙箱内正常写入（回执正确）且 UTF-8 中文读回无损 |
| `test_tools.py` | `test_truncate_output` | 5000 字符输入被截断至合理长度，保留前缀原文并附带截断提示 |
| `test_tools.py` | `test_run_python_normal_and_error` | `print(2 + 3)` 退出码为 0 返回 5；`print(1 / 0)` 不崩溃并返回 `ZeroDivisionError` |
| `test_agent.py` | `test_agent_max_steps_guard` | 死循环模型在第 3 步被 `max_steps=3` 强制刹车并给出安全停止提示 |
| `test_agent.py` | `test_agent_hitl_reject_write_file` | 模拟人工敲 `n`：硬盘未建 `danger.txt`、回传 `role="tool"` 拒绝消息、JSONL 记录 `approved=False` |
| `test_agent.py` | `test_agent_error_recovery` | 模型第 1 步读不存在文件 `ghost.txt`：系统不崩溃、报错塞入 `role="tool"`、第 2 步正常收尾 |

---

## 四、核心代码导读

- **[`pytest.ini`](../pytest.ini)**：仅两行核心配置（`asyncio_mode = auto` 与 `pythonpath = .`），省去给每个异步测试手加 `@pytest.mark.asyncio` 装饰器的样板代码。
- **[`test/test_tools.py`](../test/test_tools.py)**：整模块导入 `import day4_tools`，使用 `monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)` 切换沙箱，覆盖路径穿越、读写闭环、截断与子进程容错。
- **[`test/test_agent.py`](../test/test_agent.py)**：整模块导入 `import day6_stream_agent as agent`，成对隔离 `WORKSPACE_DIR` 与 `agent.LOGS_DIR`，通过 `fake_llm`（严格保持与真实 `stream_llm_with_retry` 相同的异步签名与 5 键返回字典）和 `monkeypatch.setattr("builtins.input", lambda _: "n")` 驱动全自动端到端断言。

---

## 五、工程避坑与高频 Q&A

### Q1：为什么测试文件开头要写 `import day4_tools`，不能写 `from day4_tools import safe_path`？
因为测试里需要执行 `monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)` 去替换 `day4_tools` 模块内部的全局变量。只有导入整个模块对象才能修改其命名空间内的属性；如果用 `from ... import` 单独拷贝了函数或变量，替换不会对模块内部生效。

### Q2：`with pytest.raises(ValueError, match="安全拦截"):` 为什么两个恶意路径必须分开写两个 `with`？
`with pytest.raises(...)` 的作用类似于“异常捕兽夹”：缩进块内第一行一旦抛出 `ValueError`，控制流会立刻跳出 `with` 块完成断言，**第二行永远不会被执行到**。因此每个独立的恶意路径用例都必须放在各自的 `with` 块中。

### Q3：测 Agent 主循环时，为什么 `WORKSPACE_DIR` 和 `agent.LOGS_DIR` 必须成对隔离？
如果只替换了 `day4_tools.WORKSPACE_DIR` 而漏掉了 `agent.LOGS_DIR`（或者替换后忘了执行 `logs_dir.mkdir()`），每次运行 `pytest` 都会往项目真实的 `logs/` 目录写入测试日志，甚至触发目录不存在报错。

### Q4：在 `test_agent_error_recovery` 中，为什么报错信息断言在 `tool_msgs[0]["content"]`，而不是 `answer`？
要分清协议层数据与面向用户的最终回答：工具抛出的 `"不存在"` 文本是作为 `role="tool"` 塞进 `messages` 里给大模型看的；而 `answer` 是第 2 步大模型读完报错后整理给人类看的最终答复（如 `"未找到该文件"`）。

<details>
<summary>Python 语法补课角：Fixture 名称约定、nonlocal、builtins.input 与缓存目录</summary>

1. **Fixture 参数名必须精确拼写**：
   `pytest` 靠函数形参名自动注入内置 Fixture，只能写 `tmp_path` 和 `monkeypatch`，拼错（如 `temp_path`）会直接报 `fixture not found`。
2. **`nonlocal call_count` 的作用**：
   当内层嵌套函数 `fake_llm` 需要修改外层测试函数里的计数器 `call_count += 1` 时，必须声明 `nonlocal call_count`，否则 Python 会把它当成未初始化的局部变量报 `UnboundLocalError`。
3. **`monkeypatch.setattr("builtins.input", lambda _: "n")`**：
   将 Python 全局内置函数 `input()` 临时替换为“忽略提示文字参数 `_`、永远返回 `'n'`”的单行匿名函数，实现全自动 HITL 拒绝测试。
4. **`__pycache__/` 与 `.pytest_cache/` 是什么？**
   分别是 Python 编译生成的字节码缓存（`.pyc`）和 `pytest` 的上次运行状态缓存，属于本机可随时删除的临时文件，**必须写进 `.gitignore`，绝不提交到 GitHub**。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **契约与边界优先于大模型内容断言**：不对真实大模型输出的措辞做脆弱的字符串匹配，而是通过 Mock 将“确定性的工程骨架（安全拦截、步数护栏、协议配对、异常自愈、日志落盘）”从“非确定性的模型推理”中剥离出来做 100% 确定性回归测试。
- **零侵入可测性**：借助 `monkeypatch` 实现无侵入测试，为后续重构为更易注入依赖的模块化结构（Week 2）保留了完整的回归安全网。

### 验收清单
- [x] 在根目录运行 `pytest -v`，`test_tools.py`（4 个）与 `test_agent.py`（3 个）共计 7 个测试用例在 1 秒内全部绿色 `PASSED`。
- [x] 运行测试后，项目真实 `workspace/` 与 `logs/` 目录未新增任何测试残留文件。
- [x] `.gitignore` 完整覆盖 `.env`、`.venv/`、`.idea/`、`__pycache__/`、`logs/`、`.pytest_cache/`。

> **演进衔接（→ Day 8）**：Day 7 完成了 Week 1 的底座与质检线。进入 Week 2 后，随着多轮对话与复杂工具链路的加长，上下文膨胀带来的成本飙升与注意力退化成为头号瓶颈。Day 8 将实现生产级上下文自动压缩（Context Compaction）。
