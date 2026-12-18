from pathlib import Path
from pydantic import BaseModel, Field

# 锁定agent只能操作这个目录
WORKSPACE_DIR = Path('workspace').resolve()
WORKSPACE_DIR.mkdir(exist_ok=True)


def safe_path(filename: str) -> Path:
    """安全校验，防止模型传入'../../.env'，去越权访问工作区外面的文件"""
    target = (WORKSPACE_DIR / filename).resolve()
    if not target.is_relative_to(WORKSPACE_DIR):
        raise ValueError(f"安全拦截，禁止访问工作区以外的路径'{filename}'")
    return target


# ===== 1. 定义每个工具的参数结构（确定AI返回的json数据格式） =====
class ListFilesArgs(BaseModel):
    "统一模板"
    pass


class ReadFileArgs(BaseModel):
    filename: str = Field(description="workspace目录下的文件名，例如notes.txt")


class WriteFileArgs(BaseModel):
    filename: str = Field(description="要写入的文件名（位于 workspace 目录下），例如 todo.md")
    content: str = Field(description="要写入文件的完整文本内容")


# ===== 2. 定义真正干活的 Python 函数（返回值统一为 str，方便塞回给大模型） =====
def list_files() -> str:
    files = [p.name for p in WORKSPACE_DIR.iterdir() if p.is_file()]
    if not files:
        return "workspace目录目前为空"
    return "当前文件列表:" + ",".join(files)


def read_file(filename: str) -> str:
    path = safe_path(filename)
    if not path.exists():
        return f"错误：文件 '{filename}' 不存在。可以先调用 list_files 查看现有文件。"
    return path.read_text(encoding="utf-8")


def write_file(filename: str, content: str) -> str:
    path = safe_path(filename)
    path.write_text(content, encoding="utf-8")
    return f"成功写入文件 '{filename}'，共 {len(content)} 个字符。"


# ===== 3. 极简工具注册表：把“函数 + 参数模型 + 说明书”统一管起来 =====
def make_tool_schema(name: str, description: str, args_model: type[BaseModel]) -> dict:
    """自动把 Pydantic 模型转成 OpenAI/DeepSeek 要求的 tools 格式"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args_model.model_json_schema(),
        },
    }


# 调用工具自用花名册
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

# 传给 API 的工具说明书列表（给AI看的）
TOOL_SCHEMAS = [item["schema"] for item in TOOLS_REGISTRY.values()]
