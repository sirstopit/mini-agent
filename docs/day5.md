# Day 5：asyncio 异步并发工具调用与指数退避重试

> **对应代码**：[`day5_async_agent.py`](../day5_async_agent.py)（零改动复用 [`day4_tools.py`](../day4_tools.py)）

---

## 一、当日要解决的问题与目标

Day 4 的 Agent 已经能搜索、写代码并读写文件，但在真实生产环境下存在 **3 个典型工程短板**：

1. **串行等待耗时翻倍**：Agent 运行时 95% 以上的时间都在等待网络 IO（LLM 响应、Tavily 搜索）。当模型在同一轮同时下达 3 个互不依赖的 `web_search` 时，同步 `for` 循环只能排队执行（$2\text{s} + 2\text{s} + 2\text{s} = 6\text{s}$）。
2. **网络抖动导致任务崩溃**：外部 LLM 接口偶发超时、限流（429）或服务端繁忙（5xx）属于常态，缺少显式超时与差异化重试策略会导致长链路任务前功尽弃。
3. **并发与人工审批冲突**：如果把工具直接并发启动，多个高危工具的 `input()` 会同时抢占终端标准输入，且先跑完的工具结果可能打乱原本的 `tool_calls` 顺序。

**Day 5 核心目标**：
- 切换为异步客户端 `AsyncOpenAI`，在不重写 `day4_tools.py` 的前提下，通过 `asyncio.to_thread()` + `asyncio.gather()` 实现真正的多工具并发；
- 显式配置超时（`timeout=30.0`）并关闭 SDK 隐式重试（`max_retries=0`），手写可控的**指数退避重试（1s → 2s → 4s）**；
- 设计清晰的**三段式并发调度**（串行安检 → 统一并发 → 按原序回填）。

---

## 二、当日新增工具、库与核心方法速查表

| 名称 | 类型 | 解决什么问题 |
| :--- | :--- | :--- |
| `openai.AsyncOpenAI` | 第三方异步客户端 | 异步非阻塞调用大模型接口，配合 `await` 释放事件循环 |
| `timeout=30.0` / `max_retries=0` | SDK 初始化参数 | 缩短默认超长等待，并接管重试控制权避免与外层手写重试形成“3×3 套娃” |
| `RETRYABLE_ERRORS`（异常元组） | 容错分类机制 | 精准只对 `RateLimitError / APITimeoutError / APIConnectionError / InternalServerError` 重试，400/401 立刻失败 |
| `asyncio.sleep(delay)` | 标准库异步函数 | 非阻塞休眠实现指数退避（`delay = 2 ** (attempt - 1)`），绝不卡死事件循环 |
| `asyncio.to_thread()` | 标准库异步函数 | 将 `day4_tools.py` 中的同步阻塞函数（Tavily / `subprocess`）抛入后台线程池执行，消除“假异步” |
| `asyncio.gather(*tasks)` | 标准库并发调度 | 同一毫秒并发启动多个获批工具任务，总耗时从“各耗时之和”压至“最慢单任务耗时” |
| `asyncio.run(main())` | 标准库入口函数 | 在程序最外层启动异步事件循环，结束后自动清理关闭 |
| `now_str()` | 自定义辅助函数 | 输出精确到毫秒的时间戳（`HH:MM:SS.mmm`），肉眼可观测并发起止时刻 |

---

## 三、原理解析：新工具与新方法如何解决痛点

### 1. 为什么在 `async def` 里直接调同步工具会变成“假异步”？

`day4_tools.py` 中的 `tavily.search()` 和 `subprocess.run()` 都是**同步阻塞 IO**。即便把外层函数写成 `async def`，如果直接调用同步函数，Python 单线程事件循环仍会被彻底阻塞，多个工具依然串行排队。

通过 `await asyncio.to_thread(execute_tool, name, args)`，事件循环将同步阻塞调用派发给后台线程池并立刻交出控制权，马上启动下一个工具——**零改动复用旧工具箱的同时实现真并发**。

### 2. 三段式并发调度：解决 HITL 审批、并发执行与消息顺序的三角冲突

```text
模型一轮下达多个 tool_calls: [tc_1(web_search), tc_2(run_python), tc_3(web_search)]
  │
  ▼ [阶段 A：串行安检分流]（保证终端 input() 逐一有序审批，不抢键盘）
      ├─ tc_1 (只读) ──────────► 入队 approved_tool_calls
      ├─ tc_2 (高危) -> 人工审批
      │    ├─ 敲 y ────────────► 入队 approved_tool_calls
      │    └─ 敲 n ────────────► 提前写入 results_by_id[tc_2.id] = "用户拒绝..."，continue 跳过入队
      └─ tc_3 (只读) ──────────► 入队 approved_tool_calls
  │
  ▼ [阶段 B：统一并发起飞]（所有获批工具同一毫秒同时出发）
      paired_results = await asyncio.gather(*(run_tool_async(tc) for tc in approved_tool_calls))
      将返回的 (tc_id, result) 全部按编号存入 results_by_id
  │
  ▼ [阶段 C：严格按原序回填]（无论并发谁先完成，回填顺序严格与 assistant_msg.tool_calls 一致）
      for tc in assistant_msg.tool_calls:
          messages.append({"role": "tool", "tool_call_id": tc.id, "content": results_by_id[tc.id]})
```

### 3. 本项目中的 3 种 `try` 工程分工

| 位置 | 写法 | 职责 |
| :--- | :--- | :--- |
| `execute_tool()` | `try ... except Exception` | 吞掉工具校验/执行报错并转为可读文本，交给模型自我修正 |
| `call_llm_with_retry()` | `try ... except RETRYABLE_ERRORS` | 仅捕获临时网络/限流故障进行退避重试；400/401 逻辑错误直接穿透暴露 |
| `run_agent()` | `try ... finally` | 不吞异常，确保无论哪条路径退出都必打印汇总耗时与 Token |

---

## 四、核心代码导读

- **[`day5_async_agent.py`](../day5_async_agent.py)**：
  - `client = AsyncOpenAI(..., timeout=30.0, max_retries=0)`：显式配置超时并接管重试控制权；
  - `call_llm_with_retry(messages, max_attempts=3)`：指数退避（`1s → 2s → 4s`），达到最大次数时用裸 `raise` 原封不动抛出原始堆栈；
  - `run_tool_async(tc) -> tuple[str, str]`：打印毫秒级起止时间戳，通过 `asyncio.to_thread` 异步封装同步工具，返回 `(tc.id, result)` 二元组便于对号入座；
  - `run_agent(messages, max_steps=10)`：实现完整的三段式并发调度；
  - `main()` + `asyncio.run(main())`：异步多轮交互主入口。

---

## 五、工程避坑与高频 Q&A

### Q1：为什么刻意设置 `max_retries=0` 而不是依赖 SDK 自带重试？
OpenAI SDK 默认会在底层静默重试 2 次（不打日志）。关闭它有两个核心原因：
1. **避免“套娃重试”**：SDK 底层试 3 次 × 外层手写试 3 次 = 9 次，一次抖动会卡死数十秒；
2. **掌握控制权**：可打印清晰的重试日志，未来也能方便地扩展为“主模型连续失败 2 次自动切换备用模型（Fallback）”。

### Q2：为什么只重试 `RETRYABLE_ERRORS`，不直接 `except Exception`？
`400 Bad Request`（消息顺序错/参数非法）或 `401 Unauthorized`（API Key 错误）属于确定性逻辑错误，重试 100 次结果也是失败，只会白白浪费时间和额度。只有超时、断网、429 限流、5xx 服务端异常才具备“稍等一会儿可能恢复”的瞬态特征。

### Q3：编写三段式并发调度与重试逻辑时，最容易踩的 4 个实操坑是什么？
1. **环境变量名拼写错误**：`.env` 键名与 `os.getenv(...)` 差一个字母会静默拿到 `None`，初始化客户端时直接报凭据缺失；
2. **`HIGH_RISK_TOOLS` 大小写不一致**：Python 字符串区分大小写，误写成 `"WRITE_FILE"` 会导致 HITL 静默失效且完全不报错；
3. **`except` 块缩进错误**：Python 3 离开 `except ... as e:` 后会立刻销毁异常变量 `e`，若退避与打印代码少缩进一级会触发 `UnboundLocalError`；
4. **阶段 A / B / C 必须平级左对齐**：如果把阶段 B（`gather`）或阶段 C（回填）误缩进到阶段 A 的 `for tc` 循环内部，多工具并发时会因查不到尚未执行的 `tc.id` 而直接 `KeyError` 崩溃。

<details>
<summary>Python 语法补课角：asyncio.to_thread 不加括号、await 与 asyncio.run 的边界</summary>

1. **为什么 `asyncio.to_thread(execute_tool, name, args)` 里 `execute_tool` 不能加括号？**
   加括号会立刻在主线程同步执行完函数、把结果字符串传进去，彻底丧失异步并发效果。必须传函数本体，把参数依次跟在后面交由线程池延迟调用。
2. **什么时候用 `await`，什么时候用 `asyncio.run()`？**
   - `asyncio.run(main())` 是同步世界通往异步世界的“开机总闸”，整个程序只在最外层入口调用一次；
   - 进入 `async def` 内部后事件循环已经在运转，调用其他异步函数（`call_llm_with_retry`、`asyncio.sleep`、`asyncio.gather`、`asyncio.to_thread`）一律使用 `await`，绝不能在 `async def` 内部嵌套调用 `asyncio.run()`。
3. **`*(run_tool_async(tc) for tc in approved_tool_calls)` 是什么语法？**
   括号内是生成器表达式（为每个获批工具创建一个协程任务），前面的单星号 `*` 把这些任务解包成一个个独立的位置参数传给 `asyncio.gather(task1, task2, ...)`。

</details>

---

## 六、工程设计取舍与验收清单

### 工程设计取舍
- **以 `to_thread` 实现渐进式异步化**：无需为了异步并发而推倒重写底层同步工具（`subprocess` / `TavilyClient`），通过线程池桥接实现了最低改造成本的真并发。
- **确定性顺序回填**：并发完成的先后顺序由网络速度决定，但通过 `results_by_id` 字典暂存、阶段 C 按原 `tool_calls` 顺序回填，保证了消息历史与日志的可预测性。

### 验收清单
- [x] **真并发验证**：输入“同时上网搜一下 LangGraph、LlamaIndex、PydanticAI 的核心定位并整理对比表”，观察终端毫秒级日志确认 3 个 `web_search` 几乎同一毫秒出发，`[并发批次完成]` 总耗时接近单个最慢搜索而非三者之和。
- [x] **指数退避验证**：临时将 `timeout=30.0` 改为 `0.01`，验证终端按 `1s → 2s → 失败` 完整走通重试逻辑并打印异常类名，验证完毕改回 `30.0`。

> **演进衔接（→ Day 6）**：Day 5 让后端跑得又快又稳，但生成长回复时终端仍要黑屏干等数秒才一次性蹦出全文，且关闭窗口后所有执行记录便无从复盘。Day 6 将升级 SSE 流式打字机吐字、TTFT 首字延迟观测与全链路 JSONL 追踪日志。
