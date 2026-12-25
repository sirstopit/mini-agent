"""
Day 2 调度入口（day2_run.py）：单轮 Function Calling 闭环
演示大模型如何通过工具调用协议与本地文件系统交互：
1. 第 1 轮请求：携带 tools=TOOL_SCHEMAS 询问模型，由模型决定直接回答还是发起 tool_calls；
2. 本地执行：通过 execute_tool 查表 -> Pydantic 校验 -> 解包执行 -> 异常转可读文本兜底；
3. 第 2 轮请求：严格按协议顺序回填 assistant(tool_calls) 与 role="tool" 结果，由模型整合输出最终回复。

注：本脚本刻意固定为“最多 2 轮对话”的最小闭环，用于看清 Function Calling 底层协议；
多步连续决策与报错自修复循环将在 Day 3（day3_agent.py）中通过外层 ReAct 循环补齐。
"""

# 1. 标准库导入
import json
import os

# 2. 第三方库导入
from dotenv import load_dotenv
from openai import OpenAI

# 3. 本地模块导入（工具说明书列表 + 本地执行花名册）
from day2_tools import TOOL_SCHEMAS, TOOLS_REGISTRY

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)


def execute_tool(tool_name: str, raw_arguments: str) -> str:
    """
    安全解析参数、用 Pydantic 校验并执行本地工具。
    容错契约：任何参数校验失败或执行异常都捕获并转为错误文本返回，不让主流程崩溃。
    """
    if tool_name not in TOOLS_REGISTRY:
        return f"错误：未知工具 '{tool_name}'"

    entry = TOOLS_REGISTRY[tool_name]
    try:
        # 1. 将模型生成的 JSON 参数字符串解析并用 Pydantic 校验；空串兜底为 "{}" 兼容无参工具
        parsed_args = entry["args_model"].model_validate_json(raw_arguments or "{}")
        # 2. 转为普通字典并通过 ** 关键字解包传给真正的 Python 函数
        return entry["func"](**parsed_args.model_dump())
    except Exception as e:
        return f"工具执行失败 ({tool_name}): {e}"


def run_once(user_query: str) -> None:
    """执行一次完整的两轮 Function Calling 流程（提问 -> 本地调工具 -> 回传结果总结）"""
    messages = [
        {
            "role": "system",
            "content": "你是一个能操作本地 workspace 文件的助手。必要时请调用工具获取真实信息，不要编造。",
        },
        {"role": "user", "content": user_query},
    ]

    # === 第 1 轮：携带问题与工具菜单询问模型 ===
    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=messages,
        tools=TOOL_SCHEMAS,
        temperature=0.0,  # 工具选择与参数生成需要高确定性，温度设为 0
    )
    assistant_msg = response.choices[0].message

    # 如果模型判断无需调用工具，直接输出自然语言回复并结束
    if not assistant_msg.tool_calls:
        print("模型直接回复:", assistant_msg.content)
        return

    # 【API 消息顺序铁律】：必须先把包含 tool_calls 的 assistant 消息追加进历史，
    # 后续再追加对应的 role="tool" 结果消息，否则接口会报 400 Bad Request。
    messages.append(assistant_msg)

    # === 本地拦截并逐一执行模型下达的工具调用 ===
    for tc in assistant_msg.tool_calls:
        print(f"[模型请求调工具] id={tc.id} | name={tc.function.name} | args={tc.function.arguments}")
        result = execute_tool(tc.function.name, tc.function.arguments)
        print(f"[本地执行结果] {result}\n")

        # 按协议规范将执行结果与对应的 tool_call_id 配对塞回对话历史
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            }
        )

    # === 第 2 轮：带着工具执行结果再次请求模型生成面向用户的总结 ===
    final_response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=messages,
        tools=TOOL_SCHEMAS,
        temperature=0.0,
    )
    print("=== 最终回复 ===")
    print(final_response.choices[0].message.content)


if __name__ == "__main__":
    user_query = input("请输入问题: ")
    run_once(user_query)
