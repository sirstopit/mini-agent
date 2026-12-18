"""
Day 6：流式输出（Streaming + TTFT）+ 全链路 JSONL 追踪日志（TraceLogger）
在 Day 5（asyncio 异步并发 + 超时退避重试 + 三段式 HITL 调度）基础上，完成 2 项生产化升级：
1. 流式交互与首字延迟观测：
   - 开启 stream=True 与 stream_options={"include_usage": True}，实现终端打字机式实时吐字，
     消除长回答时的“黑屏干等”，并精确测量 TTFT（Time To First Token，首字延迟）。
   - 手动按 index 拼装流式分片的 tool_calls 碎片，兼容同一轮并发多工具调用；
     同时自己组装纯字典格式的 assistant_msg 塞回 messages。
2. 全链路黑匣子日志（JSONL Trace）：
   - 新增 TraceLogger，把每次运行的 4 个关键生命周期事件
     （run_start -> llm_step -> tool_call -> run_summary）以 JSONL 格式追加落盘到 logs/ 目录，
     实现类似 Langfuse 的可观测、可复盘审计能力。
"""

# 1. 标准库导入（按 PEP 8 规范集中放在最前面）
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

# 2. 第三方库导入
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

# 3. 本地模块导入（继续零改动复用 Day 4 的同步工具集，通过 asyncio.to_thread 实现并发）
from day4_tools import TOOL_SCHEMAS, TOOLS_REGISTRY

# 加载 .env 中的 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL 等配置
load_dotenv()

# 初始化异步版客户端：
# - timeout=30.0：单次请求最多等 30 秒，超时立刻抛 APITimeoutError，防止无限死等
# - max_retries=0：关闭 SDK 底层隐式重试，避免与下面手写的重试函数形成“3x3 套娃重试”
client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    timeout=30.0,
    max_retries=0,
)

# 追踪日志存放目录（需确保 .gitignore 中配置的是 logs/ 而非 log/）
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

# 使用集合（set）存高危工具黑名单：O(1) 哈希查找、无序且自动去重
# 【注意】工具名区分大小写，必须与 TOOLS_REGISTRY 中的键名完全一致（全小写）
HIGH_RISK_TOOLS = {"write_file", "run_python"}

# 仅对这 4 类“临时性网络/限流/服务端异常”做重试；400 参数错、401 Key 错不重试
RETRYABLE_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
)


class TraceLogger:
    """
    极简全链路追踪器（迷你版 Langfuse）：
    把每次任务的每一步 LLM 调用、工具执行和汇总指标以 JSONL 格式落盘，方便排错与评测。
    """

    def __init__(self):
        # 文件名使用下划线连接年月日时分秒（Windows 文件名禁止包含冒号 ':'）
        # 注意：__init__ 只负责拼好路径，真正第一次调用 log() 时才会在硬盘创建文件
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = LOGS_DIR / f"trace_{ts}.jsonl"

    def log(self, event: str, **fields) -> None:
        """
        记录一条结构化事件日志。

        关键设计：
        - **fields（参数收集）：允许调用方按需传入任意关键字参数（如 step=1, ttft_ms=520），
          自动打包成字典再通过 **fields 展开合并进 record，无需频繁修改函数签名。
        - isoformat(timespec="milliseconds")：生成带毫秒的国际标准时间戳，便于精准对齐排查。
        - open("a", encoding="utf-8")（追加模式）+ "\\n"：每写一条立刻刷盘关闭（JSONL 格式），
          哪怕任务中途崩溃，前面已写入的每一步追踪记录依然完好保留。
        - ensure_ascii=False：让中文直接可读，不被转义成 \\uXXXX 编码。
        """
        record = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "event": event,
            **fields,
        }
        with self.filepath.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def stream_llm_with_retry(messages: list, max_attempts: int = 3) -> dict:
    """
    流式调用 LLM（带指数退避重试 1s -> 2s -> 4s）：
    1. 开启 stream=True，通过 async for 实时接包并打字机式打印普通文本，同时掐表测量 TTFT；
    2. 对流式分片传回的 tool_calls 按 index 桶位逐块拼装还原；
    3. 通过 stream_options={"include_usage": True} 获取末尾尾巴包里的准确 Token 消耗。
    返回纯 Python dict（而非 SDK 对象），方便直接 append 进 messages 并写入 JSONL 日志。
    """
    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        content_parts: list[str] = []
        tool_calls_map: dict[int, dict] = {}
        prompt_tokens = 0
        completion_tokens = 0

        try:
            stream = await client.chat.completions.create(
                model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                messages=messages,
                tools=TOOL_SCHEMAS,
                temperature=0.0,
                stream=True,
                # 【隐藏开关】开启流式后默认不返回 usage，必须显式加上此项才会补发统计尾巴包
                stream_options={"include_usage": True},
            )

            printed_text = False
            async for chunk in stream:
                # 【顺序铁律 — 先抄账单，再跳过空包】
                # 1. 最后的统计尾巴包里只有 chunk.usage，而 chunk.choices 是空列表 []；
                #    使用 getattr 防止部分兼容接口缺少 usage 属性时抛 AttributeError。
                #    如果把下面的 `if not chunk.choices: continue` 写到前面，尾巴包会被直接跳过导致 Token 永远为 0！
                if getattr(chunk, "usage", None) is not None:
                    prompt_tokens = chunk.usage.prompt_tokens
                    completion_tokens = chunk.usage.completion_tokens

                # 2. 跳过 choices 为空的包（如末尾统计包），防止下一行 chunk.choices[0] 触发 IndexError
                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta

                # 3. 收到普通文本碎片：立刻实时打印，同时收集碎片用于后续入库记忆
                if delta.content:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000
                    # end="" 关闭换行保持同一行输出；flush=True 强制立刻冲刷缓冲区显示（真正打字机效果）
                    print(delta.content, end="", flush=True)
                    printed_text = True
                    # 先 append 到列表、流结束后再 "".join()，避免字符串反复 += 拷贝内存
                    content_parts.append(delta.content)

                # 4. 收到 tool_calls 碎片：以 tc_delta.index 为快递柜编号逐块拼装！
                #    当并发调多个工具时，index=0, 1, 2 的碎片可能穿插抵达，且 id/name 通常只在首包发送。
                if delta.tool_calls:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tool_calls_map:
                            tool_calls_map[idx] = {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        # 三个防御性判空：避免后续包里的 None 覆盖已有的 id，或对 None 拼接报 AttributeError/TypeError
                        if tc_delta.id:
                            tool_calls_map[idx]["id"] = tc_delta.id
                        if tc_delta.function and tc_delta.function.name:
                            tool_calls_map[idx]["function"]["name"] += tc_delta.function.name
                        if tc_delta.function and tc_delta.function.arguments:
                            tool_calls_map[idx]["function"]["arguments"] += tc_delta.function.arguments

            # 只有本轮实际向屏幕吐过文字时才补一个收尾换行，避免纯调工具轮多出空行
            if printed_text:
                print()

            # 拼装完成：把分散在列表里的文本合并，把按 index 分桶的工具字典整理成有序列表
            full_content = "".join(content_parts)
            tool_calls_list = [tool_calls_map[i] for i in sorted(tool_calls_map)]

            # 显式标注 `: dict`，告诉类型检查器后续可能会放入列表类型的 "tool_calls" 键
            assistant_msg: dict = {"role": "assistant", "content": full_content}
            # 【API 避坑】没有工具调用时千万不要塞 "tool_calls": [] 空列表，否则 API 会报 400 错误！
            if tool_calls_list:
                assistant_msg["tool_calls"] = tool_calls_list

            return {
                "message": assistant_msg,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "ttft_ms": round(ttft_ms or 0.0, 1),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        except RETRYABLE_ERRORS as e:
            if attempt == max_attempts:
                print(f"\n[重试失败] 已重试 {max_attempts} 次仍报错: {e}")
                raise
            delay = 2 ** (attempt - 1)  # 指数退避：1s -> 2s -> 4s
            print(f"\n[网络波动] 第 {attempt} 次流式调用失败 ({type(e).__name__})，{delay} 秒后重试...")
            await asyncio.sleep(delay)


def now_str() -> str:
    """返回精确到毫秒的当前时间字符串（HH:MM:SS.mmm），用于肉眼验证并发起止时刻"""
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def execute_tool(tool_name: str, raw_arguments: str) -> str:
    """
    同步执行单个本地工具（查表 -> Pydantic 校验 -> **解包传参 -> try/except 容错）。
    任何报错都会转成可读字符串返回给模型，方便模型在下一轮自主修复。
    """
    if tool_name not in TOOLS_REGISTRY:
        return f"错误：未知工具 '{tool_name}'"
    entry = TOOLS_REGISTRY[tool_name]
    try:
        parsed_args = entry["args_model"].model_validate_json(raw_arguments or "{}")
        # model_dump() 转成普通字典，** 解包成关键字参数（如 filename="a.txt"）传给工具函数
        return entry["func"](**parsed_args.model_dump())
    except Exception as e:
        return f"工具执行失败 ({tool_name}): {e}"


async def run_tool_async(tc: dict) -> tuple[str, str]:
    """
    将同步阻塞工具包装成异步任务。
    返回 (tc["id"], result) 二元组，便于并发完成后按 tool_call_id 对号入座。
    """
    t0 = time.perf_counter()
    print(f"  [{now_str()}] ▶ 开始执行: {tc['function']['name']}({tc['function']['arguments']})")

    # 【核心面试考点】day4_tools 里的 tavily/subprocess 都是同步阻塞 IO，
    # 必须通过 asyncio.to_thread 丢进后台线程池运行，才能不阻塞主事件循环实现真并发！
    # 注意：execute_tool 传的是函数本体（不加括号），参数用逗号跟在后面传入。
    result = await asyncio.to_thread(
        execute_tool, tc["function"]["name"], tc["function"]["arguments"]
    )

    cost_ms = (time.perf_counter() - t0) * 1000
    print(f"  [{now_str()}] ✔ 执行完成: {tc['function']['name']} (耗时 {cost_ms:.0f} ms)")
    return tc["id"], result


async def run_agent(messages: list, max_steps: int = 10) -> str:
    """执行一轮用户任务的多步异步 ReAct 循环（支持流式、并行工具、HITL 审批与 JSONL 追踪）"""
    total_prompt_tokens = 0
    total_completion_tokens = 0
    steps_used = 0
    start = time.perf_counter()

    # 每次用户发起新任务创建一个独立的追踪日志，记录全链路生命周期
    tracer = TraceLogger()
    tracer.log("run_start", user_query=messages[-1]["content"])

    # try ... finally 确保无论正常 return 还是撞满 max_steps，都会打印并落盘汇总统计
    try:
        # === 外层循环（纵向因果链）：每步之间存在前后依赖，必须等结果回来才能想下一步 ===
        for step in range(1, max_steps + 1):
            steps_used = step
            print(f"\n--- Step {step} ---")

            response = await stream_llm_with_retry(messages=messages)
            assistant_msg = response["message"]

            # 【API 顺序铁律】必须先把包含 tool_calls 的 assistant 消息追加进历史，
            # 后面才能追加对应的 role="tool" 结果消息，否则接口会报 400 错误。
            # Day 6 的 assistant_msg 是纯字典，所有字段用 [] / .get() 访问。
            messages.append(assistant_msg)

            # 记录并打印本轮延迟与 Token 消耗：观察 prompt_tokens 随上下文累积的增长趋势
            p_tok = response["prompt_tokens"]
            c_tok = response["completion_tokens"]
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
            print(
                f"[本轮指标] TTFT: {response['ttft_ms']} ms | LLM 耗时: {response['latency_ms']} ms | "
                f"输入 Token: {p_tok}, 输出 Token: {c_tok}"
            )

            tool_calls = assistant_msg.get("tool_calls", [])
            # 埋点 2：记录本步 LLM 调用的时延、Token 与发起的工具数量
            tracer.log(
                "llm_step",
                step=step,
                ttft_ms=response["ttft_ms"],
                latency_ms=response["latency_ms"],
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                tool_count=len(tool_calls),
            )

            # 退出条件：当模型不再发起 tool_calls，说明任务完成，返回最终回答
            # （此时回复正文已通过 stream_llm_with_retry 实时流式打印到屏幕上）
            if not tool_calls:
                return assistant_msg["content"] or ""

            # 用字典按 tool_call_id 收集所有工具的结果（含被拒绝的与并发执行完成的）
            results_by_id: dict[str, str] = {}
            approved_tool_calls = []

            # === 阶段 A：串行安检分流（先逐一审批高危工具，防止多个 input 抢终端键盘） ===
            for tc in tool_calls:
                if tc["function"]["name"] in HIGH_RISK_TOOLS:
                    # 对 run_python 先解析 JSON 还原真实换行，方便人工肉眼安全审查代码
                    if tc["function"]["name"] == "run_python":
                        try:
                            code_preview = json.loads(tc["function"]["arguments"]).get(
                                "code", ""
                            )
                            print("\n--- 待审核 Python 代码 ---")
                            print(code_preview)
                            print("--------------------------")
                        except json.JSONDecodeError:
                            pass

                    confirm = input(
                        f"⚠️ Agent 请求执行高危工具 [{tc['function']['name']}]，是否允许？(y/n): "
                    )
                    # 默认安全策略：去掉首尾空格转小写后只要不是 "y"，一律按拒绝处理
                    if confirm.strip().lower() != "y":
                        # 注意这里 tc 是字典，必须用 tc["id"]（不能写成 tc.id）
                        results_by_id[tc["id"]] = (
                            f"用户拒绝了本次 {tc['function']['name']} 操作，请不要强行重试，礼貌询问用户下一步想法。"
                        )
                        # 跳过下面入队语句，直接检查下一个工具，确保被拒工具不会被并发执行
                        continue

                # 只读安全工具 或 人工敲 y 批准的高危工具，统一加入待并发执行名单
                approved_tool_calls.append(tc)

            # 集合推导式记录获批工具 ID，用于在下面日志中准确标记 approved=True/False
            approved_ids = {tc["id"] for tc in approved_tool_calls}

            # === 阶段 B：所有获批工具通过 asyncio.gather() 真正同时并发起飞 ===
            if approved_tool_calls:
                t_batch = time.perf_counter()
                # 生成器为每个工具创建异步任务，* 单星号解包成独立位置参数传给 gather 同时启动
                paired_results = await asyncio.gather(
                    *(run_tool_async(tc) for tc in approved_tool_calls)
                )
                # 元组解包，将 (tc_id, res) 按编号存入字典
                for tc_id, res in paired_results:
                    results_by_id[tc_id] = res
                if len(approved_tool_calls) > 1:
                    print(
                        f"  [并发批次完成] {len(approved_tool_calls)} 个工具总耗时: "
                        f"{(time.perf_counter() - t_batch) * 1000:.0f} ms"
                    )

            # === 阶段 C：严格按原 tool_calls 顺序回填 messages 与写入追踪日志 ===
            for tc in tool_calls:
                result = results_by_id[tc["id"]]
                print(
                    f"[结果 {tc['function']['name']}] {result[:120]}{'...' if len(result) > 120 else ''}"
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result,
                    }
                )
                # 埋点 3：必须缩进在 `for tc in tool_calls:` 循环内部，
                # 确保一轮并发调用多个工具时，每一个工具的入参、审批状态和结果都能逐条落盘
                tracer.log(
                    "tool_call",
                    step=step,
                    tool=tc["function"]["name"],
                    args=tc["function"]["arguments"],
                    approved=tc["id"] in approved_ids,
                    result_preview=result[:200],
                )

        # 走完 max_steps 仍未结束时的安全兜底提示
        return f"达到最大步数限制 ({max_steps})，任务未完全结束，已安全停止。"
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(
            f"\n[任务汇总] 共执行 {steps_used} 步 | 总耗时: {elapsed_ms:.0f} ms | "
            f"总输入 Token: {total_prompt_tokens} | 总输出 Token: {total_completion_tokens}"
        )
        # 埋点 4：记录整次任务的最终汇总指标并提示日志文件位置
        tracer.log(
            "run_summary",
            total_steps=steps_used,
            total_latency_ms=round(elapsed_ms, 1),
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
        )
        print(f"[追踪日志] 已保存至: {tracer.filepath}")


async def main():
    """多轮交互主入口（messages 初始化在 while True 外部，且收在函数内避免全局变量）"""
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个能自主操作 workspace 目录文件的 AI Agent。"
                "可以连续多次调用工具来完成复杂任务；如果工具报错，请根据错误信息自行调整策略重试。"
                "可以连接互联网，具有联网搜索能力。"
                "可以具有本地python计算能力。"
                "凡涉及精确数学计算、统计或数据处理时，请优先调用 run_python 计算，不要靠心算。"
                # 【防工具过度触发规则（Anti-Over-Tooling）】
                # 不仅要告诉模型“能用什么工具”，更要明确“什么时候不该用工具”，
                # 防止普通问答时模型擅自写文件或为了数“400 字左右”去跑 Python 正则。
                "只有当用户明确要求创建/修改/读取文件时，才调用文件工具；"
                "普通的知识问答、概念对比或文字总结，直接用自然语言回复即可，不要擅自写文件，也不要仅为统计字数而调用 run_python。"
            ),
        }
    ]

    while True:
        query = input("\n请输入任务 (输入 quit 退出): ").strip()
        if not query:
            # 跳过空输入，避免向 API 发送无意义请求
            continue
        if query.lower() in ("quit", "exit"):
            print("再见！")
            break

        # 把本轮用户输入追加到共享的 messages 历史中，再显式传给异步 run_agent
        messages.append({"role": "user", "content": query})
        answer = await run_agent(messages)
        # 正常回复已由 stream_llm_with_retry 在运行过程中实时打字机打印完毕，这里不再重复 print(answer)；
        # 只有未经过流式打印的“步数上限兜底提示”才在此处补打出来。
        if answer.startswith("达到最大步数限制"):
            print(f"\n[提示] {answer}")


if __name__ == "__main__":
    # 最外层同步世界进入异步世界的“开机总闸”：启动事件循环运行 main()，结束后自动关闭
    asyncio.run(main())
