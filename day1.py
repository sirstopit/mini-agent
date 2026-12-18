import os
import time
from dotenv import load_dotenv
from openai import OpenAI
# 1. 从.env文件里面加载环境变量
load_dotenv()
# 2. 初始化客户端,os包完成代码和电脑操作系统打交道
client=OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)
# 3. 发起一次对话请求并计时
start=time.perf_counter()
response=client.chat.completions.create(
    model=os.getenv("DEEPSEEK_MODEL","deepseek-chat"),
    messages=[
        {"role":"system","content":"你是一个简洁、严谨的工程师助手。"},
        {"role":"user","content":"用三句话解释什么是AI AGENT."},
    ],
    temperature=0.2,
)
elapsed_ms=(time.perf_counter()-start)*1000
# 4. 取出回复和消耗统计
reply=response.choices[0].message.content
usage=response.usage

print("=== 模型回复 ===")
print(reply)
print("\n=== 调用统计 ===")
print(f"耗时: {elapsed_ms:.0f} ms")
print(f"输入 Token: {usage.prompt_tokens}, 输出 Token: {usage.completion_tokens}")
print(response.model_dump_json(indent=2))


