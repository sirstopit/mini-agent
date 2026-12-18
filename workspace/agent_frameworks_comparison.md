# LangGraph vs LlamaIndex vs PydanticAI 核心定位对比

> 整理时间：基于联网检索结果汇总（来源：CSDN、阿里云开发者社区、火山引擎开发者社区、AlgoMooc、AIBit 等）

## 一句话定位

| 框架 | 一句话核心定位 |
|---|---|
| **LangGraph** | LangChain 团队开源的**低级别图结构工作流编排框架**——用「节点 + 边 + 全局状态」的有向图建模复杂 Agent 流程，解决线性链无法表达的循环、分支、动态决策问题。 |
| **LlamaIndex** | 面向 LLM 应用的**数据框架（Data Framework）**——专注私有数据的摄入、索引与检索，是 RAG 领域的"数据专家"，近年扩展为多智能体编排平台。 |
| **PydanticAI** | Pydantic 团队推出的**类型安全的 Python Agent 框架**——把 Pydantic 的类型系统、校验与 JSON Schema 引入 LLM 应用，主打"近似 FastAPI 的开发体验"。 |

## 详细对比表

| 维度 | LangGraph | LlamaIndex | PydanticAI |
|---|---|---|---|
| **出品方** | LangChain Inc. | LlamaIndex（Jerry Liu 于 2022 年底发起，前身 GPT Index） | Pydantic 团队（Pydantic 作者） |
| **核心定位** | 低级编排框架，构建/管理/部署长期运行的有状态 Agent | 上下文增强型（Context-augmented）LLM 应用的数据框架 | 生产级生成式 AI 应用的 Python Agent 框架 |
| **抽象层级** | 低层（Low-level），精确控制 | 中层，数据链路为主 | 中层，类型与工程化为主 |
| **核心抽象** | `StateGraph`（共享状态）、节点、边（普通边/条件边/循环边） | Index（向量/树状/关键词表/知识图谱）、Retriever、QueryEngine、AgentWorkflow | `Agent`、工具（Tool）、依赖注入（Deps）、结构化输出（Pydantic Model） |
| **设计理念** | 把工作流看作**状态机**，用图建模；白盒可控、可回溯 | 打破私有数据孤岛，让 LLM 低成本高精度访问外部知识 | 把模型的不确定行为**约束在类型、Schema、工具接口和可测试代码**中 |
| **最强能力** | 循环/条件分支、持久化执行（Checkpoint）、Human-in-the-Loop、时间旅行调试、全面记忆 | 数据摄入与索引、层级索引、递归检索、混合检索、元数据过滤、200+ 数据连接器、50+ 向量库 | 类型安全、结构化输出、依赖注入、模型无关（OpenAI/Gemini/Groq/Anthropic）、Logfire 可观测 |
| **典型场景** | 复杂 RAG 闭环（检索→生成→校验→迭代）、多角色协同、长任务、需人工审核的流程 | 企业知识助手、长文档摘要、跨文档推理、复杂查询路由 | 结构化数据提取、工具调用型 Agent、多智能体编排、HITL 审批、可评测的生产系统 |
| **与 LLM 的关系** | 模型无关，节点内可放任意逻辑（LLM/工具/人工） | 模型无关，重点在数据侧 | 模型无关，重点在类型与工程侧 |
| **生态/关联** | LangChain 生态、LangSmith 调试、LangGraph Platform 部署 | LlamaHub 加载器生态、LlamaCloud | 与 Pydantic / Logfire 无缝集成；Pydantic 本身是 OpenAI SDK、LangChain、LlamaIndex 的校验基石 |
| **许可/语言** | MIT，Python + JavaScript | 开源，Python + TypeScript | 开源，Python |
| **适合谁** | 需要精细控制复杂 Agent 流程的团队 | 数据密集、RAG 为核心诉求的团队 | 重视类型安全与工程化、偏好 Python 原生体验的团队 |

## 三者关系速览

- **LangGraph = 流程骨架**：管"怎么流转"，把 LLM、工具、人工审核都封装成节点。
- **LlamaIndex = 数据底座**：管"知识从哪来"，负责数据的摄入、索引与检索。
- **PydanticAI = 工程约束层**：管"数据长什么样、怎么校验"，用类型系统保证输入输出可靠。

> 三者并非互斥：常见组合是 LlamaIndex 做检索层 + LangGraph 做流程编排；PydanticAI 则常作为独立轻量方案，或为其他框架提供类型校验能力（Pydantic 本身就是 LangChain / LlamaIndex 的依赖）。
