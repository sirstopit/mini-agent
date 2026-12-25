"""
Day 2 工具箱模块（day2_tools.py）
职责单一：只负责定义工具函数、路径安全校验、Pydantic 参数模型、JSON Schema 自动导出与工具注册表，
不包含任何 LLM API 调用逻辑，实现“工具能力层”与“编排调度层”的清晰解耦。
详细原理解析见 docs/day2.md。
"""

# 1. 标准库导入
from pathlib import Path

# 2. 第三方库导入
from pydantic import BaseModel, Field

# 将 Agent 的文件操作范围严格锁定在 workspace/ 子目录内，并解析为规范绝对路径
WORKSPACE_DIR = Path("workspace").resolve()
WORKSPACE_DIR.mkdir(exist_ok=True)


def safe_path(filename: str) -> Path:
    """
    路径穿越安全防线：
    先通过 .resolve() 将相对路径与 '..' 折叠为真实绝对路径，
    再校验目标路径是否仍位于 WORKSPACE_DIR 之内，防止模型传入 '../../.env' 越权访问敏感文件。
    """
    target = (WORKSPACE_DIR / filename).resolve()
    if not target.is_relative_to(WORKSPACE_DIR):
        raise ValueError(f"安全拦截，禁止访问工作区以外的路径'{filename}'")
    return target


# ===== 1. 定义每个工具的参数契约（既是给模型看的 Schema 来源，也是运行时的参数质检器） =====
class ListFilesArgs(BaseModel):
    """无参工具占位模型：保持与有参工具完全一致的 Pydantic 接口，便于统一调度"""

    pass


class ReadFileArgs(BaseModel):
    filename: str = Field(description="workspace目录下的文件名，例如notes.txt")


class WriteFileArgs(BaseModel):
    filename: str = Field(description="要写入的文件名（位于 workspace 目录下），例如 todo.md")
    content: str = Field(description="要写入文件的完整文本内容")


# ===== 2. 定义真正执行操作的 Python 函数（返回值统一为 str，便于直接作为 role="tool" 回传给模型） =====
def list_files() -> str:
    """列出 workspace 目录中的所有普通文件名"""
    files = [p.name for p in WORKSPACE_DIR.iterdir() if p.is_file()]
    if not files:
        return "workspace目录目前为空"
    return "当前文件列表:" + ",".join(files)


def read_file(filename: str) -> str:
    """安全读取 workspace 目录下的指定文本文件；文件不存在时返回可读提示而非抛异常崩溃"""
    path = safe_path(filename)
    if not path.exists():
        return f"错误：文件 '{filename}' 不存在。可以先调用 list_files 查看现有文件。"
    return path.read_text(encoding="utf-8")


def write_file(filename: str, content: str) -> str:
    """安全写入文本文件到 workspace 目录，返回带字符数统计的执行回执"""
    path = safe_path(filename)
    path.write_text(content, encoding="utf-8")
    return f"成功写入文件 '{filename}'，共 {len(content)} 个字符。"


# ===== 3. 极简工具注册表：将“函数本体 + 参数校验模型 + API 工具说明书”统一管理 =====
def make_tool_schema(name: str, description: str, args_model: type[BaseModel]) -> dict:
    """自动将 Pydantic 参数模型转换为 OpenAI / DeepSeek 协议要求的 function calling 工具定义"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args_model.model_json_schema(),
        },
    }


# 对内使用的工具注册表（供调度层按工具名查表校验并调用，避免冗长的 if/elif 分支）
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
}

# 对外传给 API 的工具说明书列表（tools=TOOL_SCHEMAS）
TOOL_SCHEMAS = [item["schema"] for item in TOOLS_REGISTRY.values()]
