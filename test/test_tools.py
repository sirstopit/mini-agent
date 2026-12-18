"""
Day 7 工具层单元测试（tests / test_tools.py）

使用说明：
1. pytest 自动发现规则：只要文件名以 test_ 开头、测试函数名也以 test_ 开头，
   在项目根目录运行 `pytest -v` 就会自动全部扫出来执行，无需写 if __name__ == "__main__":。
2. 本文件全部测底层工具契约（路径防穿越、读写隔离、超长截断、Python 子进程执行与报错捕获），
   全程不联网、不调大模型 API、不碰真实的 workspace/ 目录。
"""

import pytest

# 【关键技巧】必须整块导入模块对象（import day4_tools），而不能写 from day4_tools import ...。
# 原因：后面需要用 monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path) 去临时掉包模块内部的全局变量；
# 如果用 from ... import 只拿到了值拷贝，掉包就不会对 day4_tools 内部的函数生效！
import day4_tools


def test_safe_path_blocks_traversal(tmp_path, monkeypatch):
    """
    测试路径穿越安全拦截：试图读取 workspace 外部文件时必须抛出 ValueError。

    Fixture（自动配送装备）说明：
    - tmp_path：pytest 内置在系统临时目录中自动创建的一次性空文件夹（测完自动清理，不污染项目）。
    - monkeypatch：pytest 内置的“临时掉包工具”，只在当前测试函数运行期间生效，函数一结束自动还原。
    """
    # 先把安全目录临时切到一次性演习场 tmp_path，保证测试彻底独立于本机环境
    monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)

    # with pytest.raises(...) 相当于“异常捕兽夹”：
    # 缩进里面的代码必须抛出 ValueError 且报错文字包含 "安全拦截"，测试才算 PASSED；
    # 如果没报错（说明黑客翻墙成功了），测试立刻亮红灯 FAILED！
    with pytest.raises(ValueError, match="安全拦截"):
        day4_tools.safe_path("../.env")

    # 【极易踩坑点】不能把两句放进同一个 with 里！
    # 因为第一行一抛出异常就会立刻跳出 with 块，第二行永远不会被执行到，所以必须分开写两个 with。
    with pytest.raises(ValueError, match="安全拦截"):
        day4_tools.safe_path("../../Windows/System32/cmd.exe")


def test_write_and_read_file(tmp_path, monkeypatch):
    """测试在临时工作区正常读写文件，验证功能完整且不弄脏真实的 workspace/"""
    # 每个测试函数互相独立（上一函数结束时已自动还原），需重新指定临时沙箱目录
    monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)

    # write_file 返回给 msg 的是“操作回执单”（如“成功写入文件...”），正文内容则写进了硬盘文件里
    msg = day4_tools.write_file("hello.txt", "你好 Agent Day 7!")
    assert "成功写入" in msg  # 验证回执单正确
    assert day4_tools.read_file("hello.txt") == "你好 Agent Day 7!"  # 再把文件读回来拆箱验货（顺便测 UTF-8 中文）


def test_truncate_output():
    """
    测试超长输出截断保护是否生效。
    注意：truncate_output 是纯内存字符串处理函数，不碰硬盘目录，因此不需要申请 tmp_path 和 monkeypatch。
    """
    long_text = "A" * 5000
    result = day4_tools.truncate_output(long_text, max_chars=100)

    # 从长度、开头原文保留、末尾截断提示三个角度联合验收
    assert len(result) < 300
    assert result.startswith("A" * 100)
    assert "已截断" in result


def test_run_python_normal_and_error(tmp_path, monkeypatch):
    """测试 Python 执行器：正常代码返回 stdout，报错代码不让宿主进程崩溃并完整返回 stderr"""
    # run_python 内部设置了 cwd=WORKSPACE_DIR，因此同样切到 tmp_path 隔离
    monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)

    # 1. 验证正常计算：操作系统退出码为 0，且输出包含计算结果 5
    ok_res = day4_tools.run_python("print(2 + 3)")
    assert "退出码: 0" in ok_res
    assert "5" in ok_res

    # 2. 验证容错机制：故意执行除以零错误，宿主机不能崩溃，而是把 ZeroDivisionError 文本抓回来喂给模型自修
    err_res = day4_tools.run_python("print(1 / 0)")
    assert "退出码: 0" not in err_res
    assert "ZeroDivisionError" in err_res
