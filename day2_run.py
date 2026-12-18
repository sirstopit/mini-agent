import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from day2_tools import TOOL_SCHEMAS, TOOLS_REGISTRY

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)


def execute_tool(tool_name: str, raw_arguments: str) -> str:
    """安全解析参数、用 Pydantic 校验并执行工具；出错时返回错误文本而不是崩溃"""
    if tool_name not in TOOLS_REGISTRY:
        return f"错误：未知工具 '{tool_name}'"

    entry = TOOLS_REGISTRY[tool_name]
    try:
        # 1. 把模型给的 JSON 字符串解析并用 Pydantic 校验
        parsed_args = entry["args_model"].model_validate_json(raw_arguments or "{}")
        # 2. 解包参数调用真正的 Python 函数
        return entry["func"](**parsed_args.model_dump())
    except Exception as e:
        return f"工具执行失败 ({tool_name}): {e}"


def run_once(user_query: str) -> None:
    messages = [
        {"role": "system", "content": "你是一个能操作本地 workspace 文件的助手。必要时请调用工具获取真实信息，不要编造。"},
        {"role": "user", "content": user_query},
    ]

    # === 第 1 轮：把问题 + 工具说明书发给 DeepSeek ===
    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=messages,
        tools=TOOL_SCHEMAS,
        temperature=0.0,
    )
    assistant_msg = response.choices[0].message

    # 如果模型觉得不需要调工具，直接打印回复结束
    if not assistant_msg.tool_calls:
        print("模型直接回复:", assistant_msg.content)
        return

    # 【极易踩坑点】：必须先把包含 tool_calls 的 assistant 消息追加进历史！
    messages.append(assistant_msg)

    # === 本地执行模型请求的每一个工具 ===
    for tc in assistant_msg.tool_calls:
        print(f"[模型请求调工具] id={tc.id} | name={tc.function.name} | args={tc.function.arguments}")
        result = execute_tool(tc.function.name, tc.function.arguments)
        print(f"[本地执行结果] {result}\n")

        # 把执行结果按协议格式（role="tool" + 对应的 tool_call_id）塞回对话历史
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            }
        )

    # === 第 2 轮：带着工具执行结果再问一次 DeepSeek ===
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
