"""
Day 1（上）：原生 OpenAI 兼容 SDK 调用与基础可观测性
本文件完成 Agent 工程的最小起点（零框架直连大模型）：
1. 通过 python-dotenv 从本地 .env 安全读取 API 密钥与接口地址，避免硬编码泄密；
2. 使用标准 OpenAI 协议客户端调用 DeepSeek Chat Completions 接口；
3. 使用高精度计时器（time.perf_counter）统计端到端耗时，并读取 usage 中的输入/输出 Token 消耗；
4. 打印完整响应结构（model_dump_json），直观理解大模型的标准返回协议。
"""

# 1. 标准库导入
import os
import time

# 2. 第三方库导入
from dotenv import load_dotenv
from openai import OpenAI

# 1. 从项目根目录的 .env 文件加载环境变量（DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL）
load_dotenv()

# 2. 初始化 OpenAI 兼容客户端（通过替换 base_url 与 api_key 无缝对接 DeepSeek 等兼容服务）
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)

# 3. 发起一次对话请求，并使用单调高精度计时器测量接口延迟
start = time.perf_counter()
response = client.chat.completions.create(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    messages=[
        {"role": "system", "content": "你是一个简洁、严谨的工程师助手。"},
        {"role": "user", "content": "用三句话解释什么是AI AGENT."},
    ],
    # 低温参数降低输出随机性，让技术说明更稳定严谨
    temperature=0.2,
)
elapsed_ms = (time.perf_counter() - start) * 1000

# 4. 提取回复文本与 Token 账单统计
reply = response.choices[0].message.content
usage = response.usage

print("=== 模型回复 ===")
print(reply)
print("\n=== 调用统计 ===")
print(f"耗时: {elapsed_ms:.0f} ms")
print(f"输入 Token: {usage.prompt_tokens}, 输出 Token: {usage.completion_tokens}")
# 将 SDK 响应对象（基于 Pydantic BaseModel）序列化为缩进良好的 JSON 文本，便于观察完整协议字段
print(response.model_dump_json(indent=2))
