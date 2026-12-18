# Mini-Agent（零框架手写异步流式 ReAct Agent）

不依赖 LangChain / AutoGen 等重型框架，基于 Python 与 OpenAI 兼容协议（已接入 DeepSeek API）从零构建的渐进式 AI Agent 实战项目，完整记录从基础结构化输出到生产级并发、流式追踪与自动化单元测试的 7 天工程演进。

## 核心能力

- **结构化输出与参数校验**：基于 `Pydantic v2` 自动生成工具 JSON Schema，并对模型入参做严格类型校验与解包。
- **自主 ReAct 多步循环**：支持“思考 → 调工具 → 观察结果（含报错自修复）→ 再决策”，内置 `max_steps` 防死循环上限与多轮对话记忆。
- **工具生态与安全沙箱**：
  - 本地文件读写（`list_files` / `read_file` / `write_file`），内置 `safe_path` 路径穿越拦截；
  - Python 代码执行器（`run_python`），通过独立子进程执行并限定工作目录、10 秒超时强杀及 UTF-8 编码隔离；
  - 联网搜索（`web_search`），接入 Tavily Search API；
  - 上下文保护（`truncate_output`），自动截断超长工具输出，防止撑爆上下文窗口。
- **高危操作人工审批（HITL）**：执行 `write_file` / `run_python` 前暂停并展示待执行代码或参数，经人工 `y/n` 确认后放行，拒绝时回传规范 `tool` 消息。
- **异步真并发与网络容错**：基于 `AsyncOpenAI`、`asyncio.to_thread` 与 `asyncio.gather` 实现多工具真并发执行，并针对限流/超时/5xx 错误实现指数退避重试。
- **流式交互与全链路可观测性**：支持 `stream=True` 打字机实时吐字、精确测量首字延迟（TTFT）、按 `index` 拼装流式碎片 `tool_calls`，并通过 `TraceLogger` 将完整运行轨迹落盘为 JSONL 日志。
- **零成本自动化单元测试**：使用 `pytest`、`pytest-asyncio`、`tmp_path` 与 `monkeypatch`（Mock 假大模型与终端输入），离线毫秒级验证安全防线、防死循环、HITL 拒绝与报错恢复。

## 7 天学习演进与文件导航

| 阶段 | 核心主题 | 代码文件 | 学习笔记 |
| :--- | :--- | :--- | :--- |
| **Day 1** | 原生 API 调用与 Pydantic 结构化输出 | `day1.py`, `day1_sturcture.py` | `pydantic说明.txt` |
| **Day 2** | Tool 注册表、单轮 Function Calling 与路径安全校验 | `day2_tools.py`, `day2_run.py` | `day2说明.txt` |
| **Day 3** | ReAct 多步循环、HITL 审批、Token 统计与多轮记忆 | `day3_agent.py` | `day3说明.txt` |
| **Day 4** | Python 代码执行器、Tavily 联网搜索与输出截断 | `day4_tools.py`, `day4_agent.py` | `day4说明.txt` |
| **Day 5** | `asyncio` 并发工具调用与指数退避重试 | `day5_async_agent.py` | `day5说明.txt` |
| **Day 6** | SSE 流式吐字、TTFT 测量、流式工具拼接与 JSONL Trace | `day6_stream_agent.py` | `day6说明.txt` |
| **Day 7** | `pytest` Mock 单元测试（安全拦截 / 死循环 / HITL / 容错） | `test/test_tools.py`, `test/test_agent.py` | `day7说明.txt` |

## 快速开始

### 1. 安装依赖

建议使用 Python 3.10+ 虚拟环境：

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

在项目根目录创建 `.env` 文件（请勿提交到 Git）：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
TAVILY_API_KEY=your_tavily_api_key
```

### 3. 运行最新版 Agent

```bash
python day6_stream_agent.py
```

运行时所有文件读写与代码生成均隔离在 `workspace/` 目录，运行轨迹日志自动保存至 `logs/trace_*.jsonl`。

### 4. 运行自动化单元测试（0 API 费用）

```bash
pytest -v
```
