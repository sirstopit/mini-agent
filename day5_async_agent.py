"""
Day 5：异步并发工具调用（asyncio）+ 生产级网络超时与指数退避重试
在 Day 4（文件 + Python 执行 + 联网搜索）基础上，补齐 3 大工程化能力：
1. 异步并发提速：使用 AsyncOpenAI + asyncio.to_thread + asyncio.gather，
   让同一轮里互不依赖的多个工具（如多路联网搜索）真正同时出发、并行执行。
2. 网络防崩与自愈：显式配置超时（timeout=30.0）并手写指数退避重试（1s -> 2s -> 4s），
   只对临时性网络/限流故障重试，400/401 等逻辑错误立刻暴露。
3. 三段式并发调度（先审批 -> 再并发 -> 按序回填）：
   解决“并发执行”与“HITL 人工审批抢终端输入 / 返回顺序错乱”之间的冲突。
"""

# 1. 标准库导入
import asyncio
import json
import os
import time
from datetime import datetime

# 2. 第三方库导入
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

# 3. 本地模块导入（直接复用 Day 4 的同步工具集，通过 asyncio.to_thread 无痛实现并发）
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

# 使用集合（set，花括号无冒号）存高危工具黑名单：O(1) 哈希查找、无序且自动去重
# 【注意】工具名区分大小写，必须与 TOOLS_REGISTRY 中的键名完全一致（全小写）
HIGH_RISK_TOOLS = {"write_file", "run_python"}

# 仅对这 4 类“临时性网络/限流/服务端异常”做重试；400 参数错、401 Key 错不重试
RETRYABLE_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
)


async def call_llm_with_retry(messages: list, max_attempts: int = 3):
    """
    带指数退避重试（1s -> 2s -> 4s）的异步 LLM 调用封装。
    成功时在 try 内直接 return 结束循环；仅捕获 RETRYABLE_ERRORS 后休眠重试。
    """
    # range(1, max_attempts + 1) 生成 1, 2, 3，方便打印人性化日志与判断最后一次机会
    for attempt in range(1, max_attempts + 1):
        try:
            return await client.chat.completions.create(
                model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                messages=messages,
                tools=TOOL_SCHEMAS,
                temperature=0.0,  # Agent 决策和工具填参需要高确定性，温度设为 0
            )
        except RETRYABLE_ERRORS as e:
            # 已用完最后一次尝试仍失败：用单独的 raise 原封不动抛出原始异常堆栈
            if attempt == max_attempts:
                print(f"[重试失败] 已重试 {max_attempts} 次仍报错: {e}")
                raise
            # 指数退避计算：第 1 次失败等 2^0=1 秒，第 2 次等 2^1=2 秒...
            delay = 2 ** (attempt - 1)
            print(
                f"[网络波动] 第 {attempt} 次调用失败 ({type(e).__name__})，{delay} 秒后重试..."
            )
            # 必须使用异步休眠 asyncio.sleep，不能用会卡死整个事件循环的 time.sleep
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


async def run_tool_async(tc) -> tuple[str, str]:
    """
    将同步阻塞工具包装成异步任务。
    返回 (tc.id, result) 二元组，便于并发完成后按 tool_call_id 对号入座。
    """
    t0 = time.perf_counter()
    print(f"  [{now_str()}] ▶ 开始执行: {tc.function.name}({tc.function.arguments})")

    # 【异步并发关键】day4_tools 里的 tavily/subprocess 都是同步阻塞 IO，
    # 必须通过 asyncio.to_thread 丢进后台线程池运行，才能不阻塞主事件循环实现真并发！
    # 注意：execute_tool 传的是函数本体（不加括号），参数用逗号跟在后面传入。
    result = await asyncio.to_thread(
        execute_tool, tc.function.name, tc.function.arguments
    )

    cost_ms = (time.perf_counter() - t0) * 1000
    print(f"  [{now_str()}] ✔ 执行完成: {tc.function.name} (耗时 {cost_ms:.0f} ms)")
    return tc.id, result


async def run_agent(messages: list, max_steps: int = 10) -> str:
    """执行一轮用户任务的多步异步 ReAct 循环（支持并行工具调用与 HITL 审批）"""
    total_prompt_tokens = 0
    total_completion_tokens = 0
    steps_used = 0
    start = time.perf_counter()

    # try ... finally 确保无论正常 return 还是撞满 max_steps，都会打印汇总统计
    try:
        # === 外层循环（纵向因果链）：每步之间存在前后依赖，必须等结果回来才能想下一步 ===
        for step in range(1, max_steps + 1):
            steps_used = step
            print(f"\n--- Step {step} ---")

            response = await call_llm_with_retry(messages=messages)
            assistant_msg = response.choices[0].message

            # 【API 顺序铁律】必须先把包含 tool_calls 的 assistant 消息追加进历史，
            # 后面才能追加对应的 role="tool" 结果消息，否则接口会报 400 错误。
            messages.append(assistant_msg)

            # 记录并打印本轮 Token 消耗：观察 prompt_tokens 随上下文累积的增长趋势
            p_tok = response.usage.prompt_tokens
            c_tok = response.usage.completion_tokens
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
            print(f"[本轮 Token] 输入: {p_tok}, 输出: {c_tok}")

            # 退出条件：当模型不再发起 tool_calls，说明任务完成，返回最终回答
            if not assistant_msg.tool_calls:
                return assistant_msg.content or ""

            # 如果模型在调工具的同时附带了思考/说明文字，打印出来方便观察推理过程
            if assistant_msg.content:
                print(f"[思考] {assistant_msg.content}")

            # 用字典按 tool_call_id 收集所有工具的结果（含被拒绝的与并发执行完成的）
            results_by_id: dict[str, str] = {}
            approved_tool_calls = []

            # === 阶段 A：串行安检分流（先逐一审批高危工具，防止多个 input 抢终端键盘） ===
            for tc in assistant_msg.tool_calls:
                if tc.function.name in HIGH_RISK_TOOLS:
                    # 对 run_python 先解析 JSON 还原真实换行，方便人工肉眼安全审查代码
                    if tc.function.name == "run_python":
                        try:
                            code_preview = json.loads(tc.function.arguments).get(
                                "code", ""
                            )
                            print("\n--- 待审核 Python 代码 ---")
                            print(code_preview)
                            print("--------------------------")
                        except json.JSONDecodeError:
                            pass

                    confirm = input(
                        f"⚠️ Agent 请求执行高危工具 [{tc.function.name}]，是否允许？(y/n): "
                    )
                    # 默认安全策略：去掉首尾空格转小写后只要不是 "y"，一律按拒绝处理
                    if confirm.strip().lower() != "y":
                        results_by_id[tc.id] = (
                            f"用户拒绝了本次 {tc.function.name} 操作，请不要强行重试，礼貌询问用户下一步想法。"
                        )
                        # 跳过下面入队语句，直接检查下一个工具，确保被拒工具不会被并发执行
                        continue

                # 只读安全工具 或 人工敲 y 批准的高危工具，统一加入待并发执行名单
                approved_tool_calls.append(tc)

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

            # === 阶段 C：严格按原 tool_calls 顺序回填 messages（不受并发完成先后影响） ===
            for tc in assistant_msg.tool_calls:
                result = results_by_id[tc.id]
                print(
                    f"[结果 {tc.function.name}] {result[:120]}{'...' if len(result) > 120 else ''}"
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )

        # 走完 max_steps 仍未结束时的安全兜底提示
        return f"达到最大步数限制 ({max_steps})，任务未完全结束，已安全停止。"
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(
            f"\n[任务汇总] 共执行 {steps_used} 步 | 总耗时: {elapsed_ms:.0f} ms | "
            f"总输入 Token: {total_prompt_tokens} | 总输出 Token: {total_completion_tokens}"
        )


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
        print("\n=== 最终回复 ===")
        print(answer)


if __name__ == "__main__":
    # 最外层同步世界进入异步世界的“开机总闸”：启动事件循环运行 main()，结束后自动关闭
    asyncio.run(main())
