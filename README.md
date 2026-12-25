# Mini-Agent：零框架渐进式手写异步流式 ReAct Agent

不依赖 LangChain / AutoGen 等重型编排框架，基于纯 Python 与 OpenAI 兼容协议（已接入 DeepSeek API）从零构建的渐进式 AI Agent 实战仓库。

项目按 **Day 1 → Day 8** 逐步演进，每一天均配有**完整可运行代码**与**教科书级配套文档**（涵盖当日痛点、新增工具与函数速查、原理解析、代码导读、工程避坑与验收清单），完整呈现一个生产风 Agent 从最简 API 调用到异步并发、流式追踪、Mock 单元测试与上下文自动压缩的工程化落地过程。

---

## 系统架构总览（最新版：`day8_compact_agent.py`）

```text
用户输入 (多轮持久化 messages)
  │
  ▼
[上下文治理层] compact_messages()
  ├─ 预算估算 (estimate_messages_tokens)
  ├─ 协议安全切分 (find_safe_split_index，绝不劈裂 assistant/tool 配对)
  └─ 静默 LLM 结构化摘要 + 原地瘦身 (保留 system 兼容 Prompt Caching)
  │
  ▼
[ReAct 主循环层] run_agent(messages, max_steps=10)
  ├─ 流式大模型调用 (stream_llm_with_retry)：打字机吐字 / TTFT 测量 / index 分桶拼装 tool_calls / 指数退避重试
  ├─ 阶段 A（串行安检）：HIGH_RISK_TOOLS 人工审批（HITL），run_python 换行预览代码
  ├─ 阶段 B（并行执行）：asyncio.to_thread + asyncio.gather 真并发执行获批工具
  └─ 阶段 C（按序回填）：严格按 tool_call_id 原序回填 messages
  │
  ├──► [工具能力层] day4_tools.py (Pydantic 参数校验 + safe_path 沙箱 + truncate_output 截断)
  │      ├─ list_files / read_file / write_file
  │      ├─ web_search (Tavily 实时搜索)
  │      └─ run_python (独立子进程、工作目录锁定、UTF-8 隔离、10s 超时强杀)
  │
  └──► [可观测与质量保障层]
         ├─ TraceLogger：run_start / context_compaction / llm_step / tool_call / run_summary 逐行落盘 JSONL
         └─ pytest 离线测试套件：tmp_path + monkeypatch 零成本覆盖安全拦截、死循环、HITL、报错恢复与压缩边界
```

---

## 核心能力特性

- **结构化输出与参数契约**：基于 `Pydantic v2` 自动生成工具 JSON Schema，并对模型入参执行严格类型校验、枚举/边界约束与关键字解包。
- **自主 ReAct 多步循环与自修复**：支持“思考 → 调工具 → 观察结果（含 Traceback 报错自修复）→ 再决策”，内置 `max_steps` 步数护栏与跨轮次多轮记忆。
- **分层安全防线**：
  - 文件读写通过 `safe_path()`（`.resolve()` + `.is_relative_to()`）阻止路径穿越攻击；
  - `run_python` 使用独立子进程限定 `workspace/` 工作目录、强制 UTF-8 编码与 10 秒超时强杀；
  - `write_file` / `run_python` 纳入 `HIGH_RISK_TOOLS`，执行前提供人类可读代码预览并经 HITL `y/n` 审批。
- **异步真并发与网络容错**：基于 `AsyncOpenAI`、`asyncio.to_thread` 与 `asyncio.gather` 实现三段式并发调度，仅对临时网络/限流/5xx 异常执行指数退避重试（`1s → 2s → 4s`）。
- **流式交互与全链路可观测**：支持 `stream=True` 打字机实时输出、精确测量首字延迟（TTFT）、按 `index` 拼装流式碎片 `tool_calls`，通过 `TraceLogger` 落盘 JSONL 审计日志，并加入 Anti-Over-Tooling 提示词约束。
- **上下文自动压缩（Context Compaction）**：每步请求前自动估算预算，超限时在不改动 `system`（保住 Prompt Caching）、不劈裂工具调用对、不产生双 `user` 撞车的前提下，原地将早期历史浓缩为高密度结构化工作记忆。
- **零成本离线自动化测试**：基于 `pytest`、`pytest-asyncio`、`tmp_path`、`monkeypatch` 与 `SimpleNamespace`，在 1 秒内离线验证 11 项核心安全与逻辑契约。

---

## Day 1 → Day 8 渐进式学习与文档导航

> 推荐按顺序结合代码与配套文档阅读，每篇文档均按“**当日痛点 → 新增工具/方法速查 → 原理解析 → 代码导读 → 避坑 Q&A → 设计取舍与验收**”组织。

| 阶段 | 核心主题 | 解决的关键问题 | 代码文件 | 配套教程文档 |
| :--- | :--- | :--- | :--- | :--- |
| **Day 1** | 原生 API 调用与 Pydantic 结构化输出 | 大模型自由文本难解析、缺少基础耗时与 Token 观测 | [`day1.py`](day1.py)<br>[`day1_structure.py`](day1_structure.py) | [Day 1 教程](docs/day1.md) |
| **Day 2** | Tool 注册表、Function Calling 与路径安全 | 让模型安全读写本地文件、消除 `if/elif` 调度与路径穿越 | [`day2_tools.py`](day2_tools.py)<br>[`day2_run.py`](day2_run.py) | [Day 2 教程](docs/day2.md) |
| **Day 3** | ReAct 多步循环、HITL 审批与多轮记忆 | 解决两轮写死无法完成多步任务、防死循环与写操作误伤 | [`day3_agent.py`](day3_agent.py) | [Day 3 教程](docs/day3.md) |
| **Day 4** | Python 代码执行器、联网搜索与输出截断 | 消除知识离线与算术幻觉、防止超长输出撑爆上下文窗口 | [`day4_tools.py`](day4_tools.py)<br>[`day4_agent.py`](day4_agent.py) | [Day 4 教程](docs/day4.md) |
| **Day 5** | `asyncio` 异步真并发与指数退避重试 | 解决多工具串行干等、网络抖动崩溃与并发审批冲突 | [`day5_async_agent.py`](day5_async_agent.py) | [Day 5 教程](docs/day5.md) |
| **Day 6** | SSE 流式吐字、TTFT 测量与 JSONL 追踪 | 消除长回复黑屏等待、攻克流式工具碎片拼装与轨迹落盘 | [`day6_stream_agent.py`](day6_stream_agent.py) | [Day 6 教程](docs/day6.md) |
| **Day 7** | `pytest` 零成本 Mock 自动化测试 | 解决手工测试慢/贵/污染目录、稳定复现极端边界与故障 | [`pytest.ini`](pytest.ini)<br>[`test/test_tools.py`](test/test_tools.py)<br>[`test/test_agent.py`](test/test_agent.py) | [Day 7 教程](docs/day7.md) |
| **Day 8** | 上下文自动压缩（Context Compaction） | 解决长链路 Token 滚雪球膨胀与 Context Rot，防劈裂工具配对 | [`day8_compact_agent.py`](day8_compact_agent.py)<br>[`test/test_compaction.py`](test/test_compaction.py) | [Day 8 教程](docs/day8.md) |

---

## 快速开始

### 1. 安装依赖

建议使用 Python 3.10+ 虚拟环境：

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并填入真实密钥（`.env` 已在 `.gitignore` 中排除，切勿提交到仓库）：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
TAVILY_API_KEY=your_tavily_api_key
```

### 3. 运行最新版 Agent（含上下文自动压缩）

```bash
python day8_compact_agent.py
```

运行时所有文件读写与脚本生成均隔离在 `workspace/` 目录，全链路运行与压缩追踪日志自动保存至 `logs/trace_*.jsonl`。

### 4. 运行自动化单元测试（0 API 费用，离线秒跑）

```bash
pytest -v
```
