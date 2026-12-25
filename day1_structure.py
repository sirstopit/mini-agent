"""
Day 1（下）：基于 Pydantic v2 的结构化输出（Structured Outputs）
解决的核心问题：
- 大模型默认返回自由自然语言，下游程序无法稳定解析；
- 通过 Pydantic BaseModel 定义强类型契约，自动导出 JSON Schema 约束模型输出，
  再通过 model_validate_json() 在代码侧做严格校验与反序列化，将不可控文本转为强类型 Python 对象。
详细原理解析见 docs/day1.md。
"""

# 1. 标准库导入
import json
import os
import time
from typing import Literal

# 2. 第三方库导入
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

# 加载 .env 中的 API 凭据与模型配置
load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)


# 1. 用 Pydantic 定义严格的数据契约；Literal 强制枚举取值范围，避免模型自由发挥
class TaskPlan(BaseModel):
    """结构化任务规划输出模型"""

    goal: str = Field(description="用户想达成的核心目标")
    steps: list[str] = Field(description="按顺序拆解后的3到5个具体执行步骤")
    difficulty: Literal["easy", "medium", "hard"] = Field(description="任务难度")
    tools_needed: list[str] = Field(description="判断完成任务需要哪些外部工具")


# 2. 自动生成 JSON Schema 并转为中文可读的 JSON 字符串（ensure_ascii=False 防止中文被转义成 \uXXXX）
# 【DeepSeek API 规范要求】：开启 response_format={"type": "json_object"} 时，
# 提示词中必须明确出现 "JSON" 字样，否则接口会返回 400 错误。
schema_text = json.dumps(TaskPlan.model_json_schema(), ensure_ascii=False)
system_prompt = f"""
你是一个任务规划专家。请把用户的需求拆解成可执行计划。
你必须严格输出合法的 JSON 对象，且完全符合以下 JSON Schema：
{schema_text}
不要输出任何多余解释或 Markdown 代码块。
"""


def make_plan(user_request: str) -> TaskPlan:
    """将用户自然语言需求转化为经过 Pydantic 强类型校验的 TaskPlan 对象"""
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_request},
        ],
        # 强制模型输出合法 JSON 对象；temperature=0.0 保证结构化字段与格式高度稳定
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    usage = response.usage
    raw_json = response.choices[0].message.content
    print("\n=== 调用统计 ===")
    print(f"耗时: {elapsed_ms:.0f} ms")
    print(f"输入 Token: {usage.prompt_tokens}, 输出 Token: {usage.completion_tokens}")
    print("原始模型 JSON输出:\n", raw_json)
    # 3. 使用 Pydantic 校验并反序列化为 Python 对象（缺失必填字段、类型不匹配或越界枚举会直接抛 ValidationError）
    return TaskPlan.model_validate_json(raw_json)


plan = make_plan(input("请输入请求："))
print("\n=== Pydantic 校验通过后的 Python 对象 ===")
print("目标:", plan.goal)
print("难度:", plan.difficulty)
for i, step in enumerate(plan.steps, start=1):
    print(f"  步骤 {i}: {step}")
print("工具使用：")
for i, tool in enumerate(plan.tools_needed, start=1):
    print(f"  工具 {i}: {tool}")
