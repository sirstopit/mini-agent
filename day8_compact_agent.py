"""
Day 8：上下文自动压缩（Context Compaction）与长链路记忆治理
在 Day 6（流式吐字 + TTFT + 流式 tool_calls 拼装 + JSONL 追踪）基础上，补齐长对话/多步任务的核心生产能力：
1. 零依赖 Token 预算估算（estimate_tokens / estimate_messages_tokens）：
   - 在每步请求 LLM 前预估当前 messages（含 content 与 tool_calls 参数）占用的 Token 数，提前预警超窗风险。
2. 工具配对安全切分（find_safe_split_index）：
   - 严格保证切分点绝不落在 role="tool" 上，避免劈裂 assistant(tool_calls) 与 tool 响应的协议配对导致 400 报错。
3. 结构化 LLM 摘要压缩（format_messages_for_summary / compact_messages）：
   - 保持 system 提示词原封不动以兼容 Prompt Caching；
   - 将早期冗长对话与工具输出浓缩为结构化工作记忆，保留具体数值、文件名、路径与报错教训；
   - 当保留区以新一轮 user 开头时自动补入短 assistant 确认语，确保角色严格交替；
   - 通过 messages[:] = new_messages 原地替换，同步瘦身调用方持有的多轮记忆列表；
   - 在 TraceLogger 中新增 context_compaction 事件，独立记录压缩前后指标与摘要调用自身的 Token 消耗。
详细原理解析见 docs/day8.md。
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

# 上下文预算配置：
# - 生产环境可按模型窗口设为 32000~60000；本地联调与演示可设为 1500 便于直观触发压缩效果
MAX_CONTEXT_TOKENS = 1500
# 压缩时至少保留的末尾原始消息条数，确保当前正在推进的任务细节完整保真
KEEP_RECENT_MESSAGES = 4


def estimate_tokens(text: str) -> int:
    """
    轻量零依赖 Token 粗估器：
    - 中文等非 ASCII 字符（ord(ch) > 127）按约 1.5 Token/字估算；
    - 英文、数字、代码与 JSON 符号按约 0.25 Token/字符估算；
    - 末尾 `+ 1` 用于抵消 int() 向下取整带来的截断误差：防止短英文（如 "hi" -> 0.5）被截成 0，
      并遵循上下文预算“宁可保守多估 1 个、绝不少估”的工程原则。
    （生产中也可替换为 tiktoken，或直接结合上一轮 API 返回的真实 prompt_tokens）
    """
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return int(non_ascii * 1.5 + ascii_chars * 0.25) + 1


def estimate_messages_tokens(messages: list[dict]) -> int:
    """估算整个 messages 列表占用的总 Token 数（同时覆盖正文 content 与 tool_calls 参数）"""
    total = 0
    for msg in messages:
        total += 4  # 每条消息的 role 标记与 JSON 结构固定开销
        # 【防御性写法】使用 `or ""` 而非 `.get("content", "")`：
        # 当模型发起工具调用时，API 常返回 {"content": None, "tool_calls": [...]}；
        # 键存在但值为 None 时 `.get("content", "")` 仍会返回 None，而 `or ""` 可稳妥兜底为空串。
        total += estimate_tokens(msg.get("content") or "")
        # 同理用 `or []` 防止 `"tool_calls": None` 触发 TypeError
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            total += estimate_tokens(fn.get("name", ""))
            total += estimate_tokens(fn.get("arguments", ""))
    return total


def find_safe_split_index(messages: list[dict], keep_recent: int) -> int:
    """
    在 messages[1:] 中寻找安全的历史切分点 split_idx：
    - messages[0]：system 提示词（永不压缩）；
    - messages[1:split_idx]：待摘要压缩的早期历史；
    - messages[split_idx:]：原样保留的近期历史。

    核心协议铁律：messages[split_idx] 绝对不能是 role="tool"，
    否则会把 assistant(tool_calls) 压进旧历史、却把它的 tool 回复留在近期历史，引发 API 400 报错。
    返回 1 表示当前没有可安全切分出的旧历史。
    """
    if len(messages) <= keep_recent + 1:
        return 1

    # 初步切分点：从末尾往前数 keep_recent 条
    split_idx = len(messages) - keep_recent

    # 若初步切点落在 tool 消息上（含同一轮并发产生的多条连续 tool），
    # 持续前移直到对齐到发起这批工具的 assistant（或更早的 user）开头
    while split_idx > 1 and messages[split_idx].get("role") == "tool":
        split_idx -= 1

    return split_idx


def format_messages_for_summary(old_messages: list[dict]) -> str:
    """将待压缩的嵌套协议字典展平为易读纯文本流水账，避免摘要模型被原始 JSON 结构干扰"""
    lines = []
    for msg in old_messages:
        role = msg.get("role", "unknown")
        content = (msg.get("content") or "").strip()
        if role == "assistant" and msg.get("tool_calls"):
            calls = [
                f"{tc['function']['name']}({tc['function']['arguments'][:200]})"
                for tc in msg["tool_calls"]
            ]
            lines.append(f"[assistant 调工具] {', '.join(calls)}")
            if content:
                lines.append(f"[assistant 附言] {content}")
        elif role == "tool":
            # 对单条历史工具返回再做限长，防止摘要请求本身过大
            lines.append(f"[tool 返回] {content[:800]}")
        else:
            lines.append(f"[{role}] {content}")
    return "\n".join(lines)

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

async def compact_messages(
    messages: list[dict],
    max_tokens: int = MAX_CONTEXT_TOKENS,
    keep_recent: int = KEEP_RECENT_MESSAGES,
    tracer: TraceLogger | None = None,
) -> bool:
    """
    上下文自动压缩主入口：
    检查 messages 估算 Token 是否超过预算；超过则将早期历史浓缩为结构化摘要并原地替换，
    返回 True 表示触发了压缩，False 表示未超预算或暂无可安全压缩的历史。
    """
    before_tokens = estimate_messages_tokens(messages)
    if before_tokens <= max_tokens:
        return False

    split_idx = find_safe_split_index(messages, keep_recent=keep_recent)
    # 若 split_idx <= 1（例如单轮对话仅含首条 user 或整段都被 tool 链占满），则跳过本次压缩
    if split_idx <= 1:
        return False

    system_msg = messages[0]
    old_messages = messages[1:split_idx]
    recent_messages = messages[split_idx:]

    history_text = format_messages_for_summary(old_messages)
    # 结构化 4 点摘要提示词：强制保留具体数字、文件名、路径与报错教训，防止模型泛泛总结丢失关键事实
    summary_prompt = (
        "你是 AI Agent 的上下文记忆压缩器。请将下面这段早期对话与工具执行记录，"
        "浓缩为一份简洁、高信息密度的工作记忆（控制在 300 字以内），必须按以下 4 点结构输出：\n"
        "1. 用户目标与关键约束\n"
        "2. 已完成的步骤与确切结论（必须保留具体数字、文件名、路径、关键事实，严禁编造）\n"
        "3. 遇到过的报错或已排除的错误方案\n"
        "4. 当前尚未完成的事项\n\n"
        f"--- 待压缩历史 ---\n{history_text}"
    )

    # 静默调用模型生成摘要：不传 tools（防止误调工具）、不开流式（避免干扰主输出）、低温保证忠实原文
    resp = await client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[{"role": "user", "content": summary_prompt}],
        temperature=0.0,
    )
    summary = (resp.choices[0].message.content or "").strip()

    # 拼装新历史：
    # 1. 保持 system_msg 一字不动，以最大化命中服务端的 Prompt Caching（前缀缓存）；
    # 2. 若保留区首条消息也是 role="user"（多轮对话中切在新一轮提问前），
    #    自动在摘要后垫一条短 assistant 确认语，避免连续两条 user 消息触发部分模型的 400 协议错误。
    summary_block: list[dict] = [
        {
            "role": "user",
            "content": f"【以下是早期对话与工具执行的自动压缩摘要，请据此延续任务】\n{summary}",
        }
    ]
    if recent_messages and recent_messages[0].get("role") == "user":
        summary_block.append(
            {
                "role": "assistant",
                "content": "收到，我已掌握早期任务摘要与关键数据，接下来将继续执行。",
            }
        )

    # 使用 * 列表解包，将 summary_block 与 recent_messages 平铺合并为干净的一维消息列表
    new_messages = [system_msg, *summary_block, *recent_messages]
    after_tokens = estimate_messages_tokens(new_messages)
    # 摘要调用自身消耗的真实 Token 单独记账，与压缩后上下文体积（after_tokens）区分开
    summary_prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
    summary_completion_tokens = resp.usage.completion_tokens if resp.usage else 0

    # 【关键】必须使用切片原地替换（messages[:] = ...），而非重新绑定局部变量（messages = ...），
    # 这样调用方（main 函数）持有的多轮记忆列表才会同步瘦身！
    before_count = len(messages)
    messages[:] = new_messages

    print(
        f"\n[上下文压缩触发] 消息数: {before_count} -> {len(messages)} | "
        f"估算 Token: {before_tokens} -> {after_tokens}"
    )
    # 仅在调用方传入 tracer 时写入 JSONL 日志，方便独立单元测试时省略 tracer
    if tracer is not None:
        tracer.log(
            "context_compaction",
            before_msgs=before_count,
            after_msgs=len(messages),
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            summary_prompt_tokens=summary_prompt_tokens,
            summary_completion_tokens=summary_completion_tokens,
            summary_preview=summary[:300],
        )
    return True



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

    # 【异步并发关键】day4_tools 里的 tavily/subprocess 都是同步阻塞 IO，
    # 必须通过 asyncio.to_thread 丢进后台线程池运行，才能不阻塞主事件循环实现真并发！
    # 注意：execute_tool 传的是函数本体（不加括号），参数用逗号跟在后面传入。
    result = await asyncio.to_thread(
        execute_tool, tc["function"]["name"], tc["function"]["arguments"]
    )

    cost_ms = (time.perf_counter() - t0) * 1000
    print(f"  [{now_str()}] ✔ 执行完成: {tc['function']['name']} (耗时 {cost_ms:.0f} ms)")
    return tc["id"], result


async def run_agent(messages: list, max_steps: int = 10) -> str:
    """执行一轮用户任务的多步异步 ReAct 循环（支持上下文压缩、流式、并行工具、HITL 审批与 JSONL 追踪）"""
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
            # 每步调用主模型前检查上下文预算：超限则原地自动摘要瘦身，再发往 LLM
            await compact_messages(messages, tracer=tracer)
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
