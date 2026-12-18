import json
import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)


# 1.用pydantic定义我们想要的严格数据结构,用literal强制三选一
class TaskPlan(BaseModel):
    goal: str = Field(description="用户想达成的核心目标")
    steps: list[str] = Field(description="按顺序拆解后的3到5个具体执行步骤")
    difficulty: Literal["easy", "medium", "hard"] = Field(description="任务难度")
    tools_needed: list[str] = Field(description="判断完成任务需要哪些外部工具")


# 2.用pydantic模型转成JSON schema,可看pydantic说明.txt文件
# 【DeepSeek 专属避坑】：开启 json_object 模式时，提示词里必须明确出现 "JSON" 字样！
schema_text = json.dumps(TaskPlan.model_json_schema(), ensure_ascii=False)
system_prompt = f"""
你是一个任务规划专家。请把用户的需求拆解成可执行计划。
你必须严格输出合法的 JSON 对象，且完全符合以下 JSON Schema：
{schema_text}
不要输出任何多余解释或 Markdown 代码块。
"""


def make_plan(user_request: str) -> TaskPlan:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_request},
        ],
        response_format={"type": "json_object"},
        temperature=0.0
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    usage = response.usage
    raw_json = response.choices[0].message.content
    print("\n=== 调用统计 ===")
    print(f"耗时: {elapsed_ms:.0f} ms")
    print(f"输入 Token: {usage.prompt_tokens}, 输出 Token: {usage.completion_tokens}")
    print("原始模型 JSON输出:\n", raw_json)
    # 3. 用 Pydantic 校验并反序列化成 Python 对象（字段不对/类型不对会直接报错拦住）
    return TaskPlan.model_validate_json(raw_json)


plan = make_plan(input("请输入请求："))
#plan.
print("\n=== Pydantic 校验通过后的 Python 对象 ===")
print("目标:", plan.goal)
print("难度:", plan.difficulty)
for i, step in enumerate(plan.steps, start=1):
    print(f"  步骤 {i}: {step}")
print("工具使用：")
for i, tool in enumerate(plan.tools_needed, start=1):
    print(f"  工具 {i}: {tool}")
