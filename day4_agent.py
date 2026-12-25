"""
Day 4：具备联网搜索与 Python 代码执行能力的完整 Research + Coding Agent
在 Day 3 ReAct 循环基础上的核心升级：
1. 接入 day4_tools 的 5 大工具：list_files / read_file / write_file / web_search / run_python。
2. 统一高危工具拦截（HIGH_RISK_TOOLS）：将需要人工审核的工具提取为模块级集合常量，
   同时拦截有副作用的文件写入（write_file）和本机代码执行（run_python）。
3. run_python 人类可读代码预览：用 json.loads() 提取 code 字段并换行打印，方便肉眼安全审查，
   避免所有换行符挤成 \\n 难以审核。
4. 消除算术幻觉的 System Prompt：明确要求模型遇到精确计算、统计或数据处理时优先调用 run_python。
"""

# 1. 标准库导入（按字母序排列，符合 PEP 8 规范）
import json
import os
import time

# 2. 第三方库导入
from dotenv import load_dotenv
from openai import OpenAI

# 3. 本地模块导入（导入 Day 4 的 5 工具花名册与说明书）
from day4_tools import TOOL_SCHEMAS, TOOLS_REGISTRY

# 模块级高危工具集合常量：提到文件顶部避免每次循环重复创建；集合（set）做 `in` 查找为 O(1)。
# 凡是会修改本地文件或在本机进程执行代码的工具，都必须经过 HITL 人工审批。
HIGH_RISK_TOOLS = {"write_file", "run_python"}

# 从项目根目录的 .env 文件读取 DEEPSEEK_API_KEY / BASE_URL / MODEL 等配置
load_dotenv()

# 初始化兼容 OpenAI 协议的 DeepSeek 客户端
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)


def execute_tool(tool_name: str, raw_arguments: str) -> str:
    """
    安全调度并执行本地工具。

    关键设计契约：
    - 通过 TOOLS_REGISTRY 查表找到工具函数与对应的 Pydantic 参数模型；
    - 使用 model_validate_json() 校验大模型传来的 JSON 字符串参数；
    - 通过 **parsed_args.model_dump() 将参数解包传给真正的 Python 函数；
    - 全程使用 try/except 兜底：任何校验失败或运行报错都不会让程序崩溃，
      而是把清晰的报错文本作为 str 返回给模型，让模型在下一轮自己修正参数或换策略。
    """
    if tool_name not in TOOLS_REGISTRY:
        return f"错误：未知工具 '{tool_name}'"

    entry = TOOLS_REGISTRY[tool_name]
    try:
        # 空字符串兜底为 "{}"，避免无参工具传空串导致 JSON 解析失败
        parsed_args = entry["args_model"].model_validate_json(raw_arguments or "{}")
        return entry["func"](**parsed_args.model_dump())
    except Exception as e:
        return f"工具执行失败 ({tool_name}): {e}"


def run_agent(messages: list, max_steps: int = 10) -> str:
    """
    执行一轮用户任务对应的多步 ReAct Agent 循环。

    参数说明：
    - messages: 外部显式传入的完整对话历史列表（避免函数隐式依赖全局变量）。
                本函数会原地修改（append）该列表，从而天然保留本轮所有中间步骤与记忆。
    - max_steps: 最大循环步数安全护栏，防止模型陷入“重复报错 -> 重复重试”的死循环烧干余额。
    """
    total_prompt_tokens = 0
    total_completion_tokens = 0
    steps_used = 0
    start = time.perf_counter()

    # 使用 try ... finally：确保无论任务从中间 return 正常退出，还是撞满 max_steps 退出，
    # finally 里的耗时与 Token 汇总统计都一定会被执行打印（避免变成无法触达的死代码）。
    try:
        # === 外层循环（纵向因果链）：每步之间存在前后依赖，必须等工具结果回来才能想下一步 ===
        for step in range(1, max_steps + 1):
            steps_used = step
            print(f"\n--- Step {step} ---")

            response = client.chat.completions.create(
                model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                messages=messages,
                tools=TOOL_SCHEMAS,
                temperature=0.0,  # Agent 决策和工具调用需要高稳定性，温度设低
            )
            assistant_msg = response.choices[0].message

            # 【API 顺序铁律】必须先把包含 tool_calls 的 assistant 消息追加进历史，
            # 后面才能追加对应的 role="tool" 结果消息，否则接口会报 400 错误。
            messages.append(assistant_msg)

            # 记录并打印本轮 Token 消耗：可直观观察 prompt_tokens 随上下文累积逐轮增长的趋势
            p_tok = response.usage.prompt_tokens
            c_tok = response.usage.completion_tokens
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
            print(f"[本轮 Token] 输入: {p_tok}, 输出: {c_tok}")

            # 退出条件：当模型不再发起 tool_calls，说明它认为信息已足够并给出了最终回答
            if not assistant_msg.tool_calls:
                return assistant_msg.content or ""

            # 如果模型在调工具的同时附带了思考/说明文字，打印出来方便观察推理过程
            if assistant_msg.content:
                print(f"[思考] {assistant_msg.content}")

            # === 内层循环（横向批处理）：同一轮里模型下达的多个互不依赖的工具指令 ===
            for tc in assistant_msg.tool_calls:
                print(f"[调工具] {tc.function.name}({tc.function.arguments})")

                # === 安全护栏（HITL，人在回路）：有副作用的写操作与代码执行必须先经人工审批 ===
                if tc.function.name in HIGH_RISK_TOOLS:
                    # 对 run_python 单独做格式化代码预览：用 json.loads() 把 code 取出来，
                    # 让换行符真正换行显示，方便人工肉眼检查是否存在删文件、死循环或危险操作；
                    # 若模型传了残缺 JSON，catch 住 JSONDecodeError 不崩溃，继续走人工确认流程。
                    if tc.function.name == "run_python":
                        try:
                            code_preview = json.loads(tc.function.arguments).get("code", "")
                            print("\n--- 待审核 Python 代码 ---")
                            print(code_preview)
                            print("--------------------------")
                        except json.JSONDecodeError:
                            pass

                    confirm = input(f"⚠️ Agent 请求执行高危工具 [{tc.function.name}]，是否允许？(y/n): ")
                    if confirm.strip().lower() != "y":
                        # 【关键】拒绝时不能直接中断循环，必须按 tool_call_id 回传拒绝消息给模型
                        result = f"用户拒绝了本次 {tc.function.name} 操作，请不要强行重试，礼貌询问用户下一步想法。"
                    else:
                        result = execute_tool(tc.function.name, tc.function.arguments)
                else:
                    # 只读工具（list_files / read_file / web_search）无本机副作用，直接放行执行
                    result = execute_tool(tc.function.name, tc.function.arguments)

                print(f"[结果]   {result}")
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


if __name__ == "__main__":
    # 【多轮记忆关键】messages 必须在 while True 外部只初始化一次！
    # 如果放在循环内部每次重新赋值，上一轮对话和执行结果会被清空（导致每轮都“失忆”）。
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

        # 把本轮用户输入追加到共享的 messages 历史中，再显式传给 run_agent
        messages.append({"role": "user", "content": query})
        answer = run_agent(messages)
        print("\n=== 最终回复 ===")
        print(answer)
