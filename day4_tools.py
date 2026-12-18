"""
Day 4 工具箱（在 Day 2 文件读写工具基础上的 3 大升级）：
1. 工具扩充至 5 个：新增联网搜索（web_search，基于 Tavily）与本地 Python 代码执行（run_python）。
2. 上下文保护（Context Engineering）：新增 truncate_output，对读文件/搜网页/跑代码的返回值
   统一做超长截断，防止单次工具输出撑爆上下文窗口与 Token 账单。
3. 执行隔离与报错反馈：run_python 通过子进程在 workspace/ 目录内运行，带 10 秒超时强杀与
   UTF-8 编码强制，并将退出码、stdout、stderr 一并返回给模型，支持报错后自我修复。
"""

# 1. 标准库导入（按 PEP 8 规范排在最前）
import os
from pathlib import Path
import subprocess
import sys

# 2. 第三方库导入
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from tavily import TavilyClient

# 从项目根目录的 .env 读取 TAVILY_API_KEY 等环境变量
load_dotenv()

# 锁定 Agent 只能操作 workspace 这个子目录，避免误伤项目源代码或系统文件
WORKSPACE_DIR = Path("workspace").resolve()
WORKSPACE_DIR.mkdir(exist_ok=True)


def truncate_output(text: str, max_chars: int = 3000) -> str:
    """
    Context Engineering 第一招：工具输出截断保护。

    为什么必须截断：
    - 防止模型写了一句 print(range(100000)) 或读了一个几万行的 CSV，把几十万字塞进 messages，
      导致上下文窗口爆炸、账单飙升，甚至引发模型注意力退化（Context Rot）。
    - 截断末尾的提示语刻意告诉模型“被截断了以及总长度”，引导它通过筛选/切片缩小输出范围。
    """
    if len(text) <= max_chars:
        return text
    return (
        text[:max_chars]
        + f"\n...[输出过长已截断，原始总长度 {len(text)} 字符。如需查看其余部分，请缩小打印范围或筛选后输出]"
    )


def safe_path(filename: str) -> Path:
    """安全校验：将路径解析为绝对路径后，防止模型传入 '../../.env' 越权访问工作区外的文件。"""
    target = (WORKSPACE_DIR / filename).resolve()
    if not target.is_relative_to(WORKSPACE_DIR):
        raise ValueError(f"安全拦截，禁止访问工作区以外的路径'{filename}'")
    return target


# ===== 1. 定义每个工具的参数结构（决定 AI 返回的 JSON 数据格式与校验规则） =====
class ListFilesArgs(BaseModel):
    """无参工具占位模板，保证所有工具统一走 Pydantic 接口。"""

    pass


class WebSearchArgs(BaseModel):
    query: str = Field(description="要搜索的简洁关键词，支持中英文")
    # default=3：模型不传该参数时默认搜 3 条；
    # ge=1, le=5：Pydantic 数值边界约束（1 <= max_results <= 5），不仅会写进 JSON Schema
    # 提醒模型别乱填 100，即使模型硬传越界数字也会在校验阶段被拦住报错自纠。
    max_results: int = Field(
        default=3, ge=1, le=5, description="返回的搜索结果条数（1-5）"
    )


class ReadFileArgs(BaseModel):
    filename: str = Field(description="workspace目录下的文件名，例如notes.txt")


class RunPythonArgs(BaseModel):
    code: str = Field(
        description="要执行的完整 Python 代码字符串，需要展示的结果请用 print() 打印出来"
    )


class WriteFileArgs(BaseModel):
    filename: str = Field(description="要写入的文件名（位于 workspace 目录下），例如 todo.md")
    content: str = Field(description="要写入文件的完整文本内容")


# ===== 2. 定义真正干活的 Python 函数（返回值统一为 str，方便塞回给大模型） =====
def list_files() -> str:
    """列出 workspace 目录下的所有文件名。"""
    files = [p.name for p in WORKSPACE_DIR.iterdir() if p.is_file()]
    if not files:
        return "workspace目录目前为空"
    return "当前文件列表:" + ",".join(files)


def read_file(filename: str) -> str:
    """安全读取 workspace 内指定文本文件，并包一层 truncate_output 防止大文件撑爆上下文。"""
    path = safe_path(filename)
    if not path.exists():
        return f"错误：文件 '{filename}' 不存在。可以先调用 list_files 查看现有文件。"
    return truncate_output(path.read_text(encoding="utf-8"))


def web_search(query: str, max_results: int = 3) -> str:
    """
    通过 Tavily API 搜索互联网实时信息。

    工程细节：不把原始杂乱的 HTML 或整包 JSON 塞给模型，而是清洗抽取成
    “标题 + 链接 + 摘要”的干净纯文本，并经过 truncate_output 截断后返回。
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "错误：未配置 TAVILY_API_KEY，请先在 .env 中设置。"

    tavily = TavilyClient(api_key=api_key)
    res = tavily.search(query=query, max_results=max_results)

    lines = []
    for i, item in enumerate(res.get("results", []), start=1):
        lines.append(
            f"[{i}] {item.get('title', '无标题')}\n"
            f"链接: {item.get('url', '')}\n"
            f"摘要: {item.get('content', '')}"
        )
    if not lines:
        return "未搜索到相关结果，请换个关键词重试。"
    return truncate_output("\n\n".join(lines))


def write_file(filename: str, content: str) -> str:
    """安全写入文件到 workspace 目录，返回写入成功确认与字符数。"""
    path = safe_path(filename)
    path.write_text(content, encoding="utf-8")
    return f"成功写入文件 '{filename}'，共 {len(content)} 个字符。"


def run_python(code: str) -> str:
    """
    在 workspace 目录下通过子进程运行 Python 代码，带超时保护、编码控制和报错捕获。

    注意安全边界：subprocess 仅做了工作目录与超时限制，仍在当前本机系统进程中运行，
    因此必须配合 day4_agent.py 的 HITL 人工代码审核使用；生产环境需进一步升级为 Docker 沙箱。
    """
    # 【Windows 避坑 1】强制子进程标准输出用 UTF-8，防止 print("中文") 触发 GBK 乱码报错
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.run(
            # 【Windows 避坑 2】用 sys.executable 而不是写死 "python"，确保调用的是当前 .venv 虚拟环境！
            [sys.executable, "-c", code],
            cwd=WORKSPACE_DIR,  # 【隔离 3】把工作目录锁在 workspace/ 里，代码生成的 csv/txt 自动落在这里
            capture_output=True,  # 同时捕获正常输出(stdout)和报错信息(stderr)
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,  # 【护栏 4】10 秒强杀，防止 while True 死循环卡死整个程序
            env=env,
        )
    except subprocess.TimeoutExpired:
        return "执行失败：代码运行超过 10 秒已强制终止（可能存在死循环或计算量过大）。"

    # 把退出码、stdout、stderr 整理成清晰的反馈，报错时大模型就能看懂 traceback 自己修 Bug！
    parts = [f"退出码: {proc.returncode}"]
    if proc.stdout.strip():
        parts.append(f"标准输出:\n{proc.stdout.strip()}")
    if proc.stderr.strip():
        parts.append(f"错误输出:\n{proc.stderr.strip()}")
    if not proc.stdout.strip() and not proc.stderr.strip():
        parts.append("（代码已执行完毕，但没有任何 print 输出）")

    return truncate_output("\n\n".join(parts))


# ===== 3. 极简工具注册表：把“函数 + 参数模型 + 说明书”统一管起来 =====
def make_tool_schema(name: str, description: str, args_model: type[BaseModel]) -> dict:
    """自动把 Pydantic 模型转成 OpenAI/DeepSeek 要求的 tools 格式。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args_model.model_json_schema(),
        },
    }


# 调用工具自用花名册（供本地 execute_tool 查表校验与执行）
TOOLS_REGISTRY = {
    "list_files": {
        "func": list_files,
        "args_model": ListFilesArgs,
        "schema": make_tool_schema(
            name="list_files",
            description="列出 workspace 目录中的所有文件名",
            args_model=ListFilesArgs,
        ),
    },
    "read_file": {
        "func": read_file,
        "args_model": ReadFileArgs,
        "schema": make_tool_schema(
            name="read_file",
            description="读取 workspace 目录下指定文本文件的内容",
            args_model=ReadFileArgs,
        ),
    },
    "write_file": {
        "func": write_file,
        "args_model": WriteFileArgs,
        "schema": make_tool_schema(
            name="write_file",
            description="在 workspace 目录下创建文本文件以及内容",
            args_model=WriteFileArgs,
        ),
    },
    "web_search": {
        "func": web_search,
        "args_model": WebSearchArgs,
        "schema": make_tool_schema(
            name="web_search",
            description="搜索互联网实时信息、最新技术文档、新闻或最新价格数据",
            args_model=WebSearchArgs,
        ),
    },
    "run_python": {
        "func": run_python,
        "args_model": RunPythonArgs,
        "schema": make_tool_schema(
            name="run_python",
            description="在 workspace 目录内执行 Python 代码（用于精确数学计算、数据分析和生成文件），需要查看的结果请用 print() 打印，单次限时 10 秒",
            args_model=RunPythonArgs,
        ),
    },
}

# 传给 API 的工具说明书列表（给 AI 看的菜单）
TOOL_SCHEMAS = [item["schema"] for item in TOOLS_REGISTRY.values()]
