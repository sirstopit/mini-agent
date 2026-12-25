# Day 3：ReAct 多步自主循环、安全护栏与多轮记忆

> **对应代码**：[`day3_agent.py`](../day3_agent.py)（复用 [`day2_tools.py`](../day2_tools.py)）

---

## 一、当日要解决的问题与目标

Day 2 实现了单轮工具调用，但面对真实多步任务（例如“先查看 `workspace` 里有哪些文件，全部读出来，再总结写进 `summary.md`”）时会立刻暴露出 **4 个核心短板**：

1. **多步任务半途而废**：第 1 轮调完 `list_files()` 后，第 2 轮模型接着请求 `read_file()`（此时 `content` 为空），写死两轮的脚本直接打印空白并退出。
2. **无法自我纠错与失控风险**：工具报错后没有下一轮机会让模型修参重试；而一旦加上循环，又可能陷入“反复报错 → 反复重试”的死循环烧干额度。
3. **写操作缺乏安全确认**：只读工具无害，但 `write_file` 会修改本地硬盘文件，完全放权存在覆盖或误写风险。
4. **单轮失忆与成本黑盒**：每次提问重新初始化 `messages` 导致上一轮操作立刻遗忘；也看不到多步任务累计花了多少 Token 和时间。

**Day 3 核心目标**：
- 实现带 `max_steps` 护栏的 **ReAct（Reasoning + Acting）双层循环**；
- 引入 **HITL（Human-in-the-Loop，人在回路）**，在写文件前暂停征求人工确认；
- 使用 `try ... finally` 实现不漏打的耗时与 Token 统计，并将 `messages` 外置以维持跨轮次多轮记忆。

---

## 二、当日新增工具、库与核心方法速查表

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `for step in range(1, max_steps + 1)` | 外层因果循环 | 让模型自主进行多步“思考 → 调工具 → 看结果 → 再决策”，并通过 `max_steps` 强制防死循环 |
| `for tc in assistant_msg.tool_calls` | 内层批处理循环 | 在单步思考内一次性执行模型下达的多个互不依赖的工具调用 |
| `HITL` 人工审批分支 (`input`) | 安全控制机制 | 在执行有副作用的 `write_file` 前暂停并要求 `y/n` 确认；拒绝时回传规范 `role="tool"` 消息 |
| `try ... finally` | 异常与退出保障 | 确保无论从循环中间正常 `return`、撞满 `max_steps` 还是抛异常，汇总耗时与 Token 统计 100% 执行 |
| 外置 `messages` + 显式传参 `run_agent(messages)` | 状态管理模式 | 在交互主循环外持久化对话历史以实现多轮记忆，同时避免函数隐式依赖全局变量 |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 双层循环的分工：纵向因果链 vs 横向批处理

以任务 **“查看 `workspace` 所有文件，读完内容后总结写入 `summary.md`”** 为例，ReAct 循环的真实轨迹如下：

```text
外层循环（纵向因果链：后一步依赖前一步的结果）
  │
  ├─ [Step 1] 模型还不知道有哪些文件
  │    └─ 内层执行：list_files() -> 返回 "notes.txt,todo.md"
  │
  ├─ [Step 2] 模型已知文件名，读两份文件互不依赖
  │    └─ 内层横向批处理：同时下达 read_file("notes.txt") + read_file("todo.md")
  │
  ├─ [Step 3] 材料读齐，请求落盘总结
  │    └─ 内层执行：write_file("summary.md", "...")
  │         └─ 触发 HITL 拦截 -> 人工确认 (y/n) -> y 放行写入 / n 回传拒绝说明
  │
  └─ [Step 4] 所有子目标完成，tool_calls 为空 -> return 最终总结
       └─ 触发 finally：输出总步数、总耗时、总输入/输出 Token
```

### 2. 防止 AI 乱序或抢跑写文件的 4 层工程防御

大模型本质是概率系统，面对复杂任务时偶尔可能未读文件就抢跑调用 `write_file`。工程上按由软到硬分层防御：
1. **软约束（Prompt 与工具描述）**：在 System Prompt 和工具 `description` 中明确前置依赖条件；
2. **代码硬拦截（Guardrail / 动态菜单）**：同一轮同时出现只读和写操作时拒绝写入，或未满足前置状态前不暴露写工具；
3. **确定性编排（Workflow / 状态图）**：若业务步骤完全固定，用代码或状态图写死节点顺序，仅在需要理解/总结的节点调用 LLM；
4. **人工审批（HITL）**：对所有有副作用的写/删/外部发送操作强制人类二次确认（Day 3 落地）。

### 3. 为什么多步任务的输入 Token 会逐轮“滚雪球”？

大模型本身**完全无状态**，服务端不会记住上一轮内容。到了 Step 3，客户端必须把从头到尾的完整 `messages`（`system + user + Step1(assistant+tool) + Step2(assistant+tool)`）重新发送一遍并计费。因此单步 `prompt_tokens` 会随着步数单调增长——这也是后续引入**输出截断（Day 4）**与**上下文自动压缩（Day 8）**的根本动因。

---

## 四、核心代码导读

- **[`day3_agent.py`](../day3_agent.py)**：
  - `execute_tool(tool_name, raw_arguments)`：延续 Day 2 的查表校验与容错契约；
  - `run_agent(messages: list, max_steps: int = 10) -> str`：
    - `try` 块内执行 `for step` 外层循环与 `for tc` 内层循环；
    - 检测到 `not assistant_msg.tool_calls` 即提前 `return` 最终答复；
    - 对 `write_file` 执行 HITL 拦截，拒绝时跳过执行并构造合规的 `role="tool"` 拒绝消息；
    - `finally` 块汇总并打印步数、端到端耗时与累计 Token；
  - `if __name__ == "__main__":`：在 `while True` 外部初始化 `messages`，持续追加用户输入并显式传参调用 `run_agent(messages)`，形成多轮记忆。

---

## 五、工程避坑与高频 Q&A

### Q1：HITL 人工敲 `n` 拒绝写入时，为什么不能直接 `break` 或退出循环？
因为在进入内层 `for tc` 循环之前，代码已经执行了 `messages.append(assistant_msg)`（里面包含 `tool_calls`）。根据 OpenAI/DeepSeek 协议，**每一个 `tc.id` 都必须紧跟一条配对的 `role="tool"` 消息**。若直接 `break`，下一轮对话再发给 API 时会因缺少对应的 `tool` 响应而永久报 `400` 错。正确做法是跳过真实写入，把 `"用户拒绝了本次写入操作..."` 作为该 `tool_call_id` 的结果塞回 `messages`，让模型知情并礼貌收尾。

### Q2：为什么统计汇总必须用 `try ... finally`，不能直接写在 `for step` 循环后面？
当任务正常完成时，代码会在循环内部通过 `if not assistant_msg.tool_calls: return ...` 提前退出函数。如果统计代码写在循环后面而没有 `finally`，所有正常完成的任务都会跳过统计，只有撞满 `max_steps` 失败时才会打印统计。`try ... finally` 保证了任何退出路径都会执行收尾统计。

### Q3：编写 `write_file` 等工具函数时有哪些常见反模式？
1. **在工具函数里调用 `input()`**：工具参数应由大模型根据上下文自动生成；在工具内部阻塞等终端输入，放到 Web 后端（如 FastAPI）会直接卡死；
2. **算完 `safe_path()` 却用原始 `filename` 打开文件**：必须直接操作 `path = safe_path(filename)` 返回的规范路径对象，否则安全隔离形同虚设；
3. **只 `print()` 不 `return` 字符串**：`print()` 只给终端看，`return` 才是回传给大模型的观察结果，漏写 `return` 会导致返回 `None`。

### Q4：为什么 `messages` 要显式作为参数传给 `run_agent(messages)` 而不是直接读全局变量？
保持函数输入输出边界清晰、不隐式依赖全局状态。这样做既方便后续在多用户 Web 服务中为每个会话维护独立 `messages`，也方便在单元测试中自由构造测试上下文。

<details>
<summary>Python 语法补课角：列表原地修改（引用传递）与空输入跳过</summary>

1. **为什么 `run_agent(messages)` 没有返回 `messages`，外部的 `messages` 却自动保留了本轮记录？**
   Python 的列表（`list`）是可变对象，传参传递的是对象引用。在 `run_agent` 内部执行 `messages.append(...)` 会直接修改外部同一个列表对象，因此返回到 `while True` 后多轮历史自然得以延续。
2. **`if not query: continue` 的作用**：
   防止用户不小心直接敲回车（空字符串）触发一次无意义的 LLM API 调用。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **读写权限分层**：只读工具（`list_files` / `read_file`）无本地副作用，允许 Agent 多步自由探索；写工具（`write_file`）具备持久化副作用，强制纳入 HITL 人工审批防线。
- **步数上限兜底**：宁可用 `for step in range(1, max_steps + 1)` 配合安全上限退出，也绝不用无上限的 `while True` 调付费 API。

### 验收清单
- [x] 多步串联任务（查目录 → 读多文件 → 总结落盘）能够自主连续完成，不再在第 2 轮空白退出。
- [x] 触发 `write_file` 时终端暂停等待 `y/n`：敲 `y` 成功写入 `workspace/`；敲 `n` 未写入硬盘且模型礼貌询问下一步，下一轮继续对话无 `400` 报错。
- [x] 连续两轮对话中，第 2 轮能准确记住第 1 轮刚读取或写入的文件内容，且每轮均正确打印步数、耗时与 Token 统计。

> **演进衔接（→ Day 4）**：Day 3 具备了自主循环与安全审批，但工具箱还局限于本地文本读写。Day 4 将为其装配“联网搜索”与“Python 子进程代码执行器”两大重武器，并引入 Context Engineering 第一招——超长输出截断保护。
