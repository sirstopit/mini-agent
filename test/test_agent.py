"""
Day 7 Agent 主循环单元测试（test / test_agent.py）

核心技术原理（零成本、离线、100% 可复现测试异步 Agent）：
1. 依赖 pytest-asyncio + 根目录 pytest.ini（asyncio_mode = auto），可直接写 async def 测试异步循环；
2. 利用 monkeypatch 把真正联网调 DeepSeek 的 stream_llm_with_retry 临时掉包成“按剧本演戏的假大模型” fake_llm，
   实现 0 元 API 费、毫秒级跑完，且能稳定复现死循环、人工拒绝、工具报错等极端边界场景；
3. 利用 monkeypatch 替换 builtins.input 和 agent.LOGS_DIR，测试全程不卡键盘、不污染真实的 workspace/ 和 logs/。
"""

import json

import day4_tools

# 起短别名 as agent，写 agent.run_agent / agent.LOGS_DIR 更简洁
import day6_stream_agent as agent


async def test_agent_max_steps_guard(tmp_path, monkeypatch):
    """
    测试 max_steps 防死循环护栏：当大模型陷入死循环不停调工具时，必须在第 3 步安全刹车。
    因内部需 await agent.run_agent(...)，测试函数必须声明为 async def。
    """
    # 1. 隔离文件目录与日志目录（注意：替换成新路径 tmp_path / "logs" 后必须先 .mkdir() 建出来）
    monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)
    monkeypatch.setattr(agent, "LOGS_DIR", tmp_path / "logs")
    (tmp_path / "logs").mkdir()

    # 2. 造一个“永远执迷不悟调用 list_files”的假大模型替身：
    # 它的函数签名（async def、接收 messages）和返回值字典的 5 个键必须与真 stream_llm_with_retry 完全一致，
    # 这样 run_agent 调用它时才会毫无察觉。
    async def fake_llm(messages):
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        # 每步用 len(messages) 拼接出不同 id，模拟真实 API 每次生成唯一 call_id
                        "id": f"call_{len(messages)}",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": "{}"},
                    }
                ],
            },
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "ttft_ms": 10.0,
            "latency_ms": 20.0,
        }

    # 3. 把真联网函数掉包成 fake_llm（注意传入的是函数本体，不加括号）
    monkeypatch.setattr(agent, "stream_llm_with_retry", fake_llm)

    # 4. 启动测试：只允许最多走 3 步，验证返回的安全停止提示
    messages = [{"role": "user", "content": "测试死循环"}]
    answer = await agent.run_agent(messages, max_steps=3)

    assert "达到最大步数限制 (3)" in answer


async def test_agent_hitl_reject_write_file(tmp_path, monkeypatch):
    """测试 HITL 人工拒绝：模拟用户在终端敲 n 拒绝，验证未写文件、消息配对正确、JSONL 日志准确"""
    monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr(agent, "LOGS_DIR", logs_dir)

    # 【核心技巧】把 Python 内置模块 builtins 里的 input() 临时掉包成单行匿名函数：
    # lambda _: "n" 表示忽略提示文字参数（用 _ 占位），永远自动返回 "n"，防止测试卡在终端等键盘！
    monkeypatch.setattr("builtins.input", lambda _: "n")

    # 编写分两幕演戏的假大模型：第 1 步请求高危工具 write_file，第 2 步收到拒绝后礼貌收尾
    call_count = 0

    async def fake_llm(messages):
        # 【Python 作用域规则】内层函数想修改外层的普通变量 call_count，必须先声明 nonlocal
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_write_1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": '{"filename": "danger.txt", "content": "hack"}',
                            },
                        }
                    ],
                },
                "prompt_tokens": 100,
                "completion_tokens": 30,
                "ttft_ms": 10.0,
                "latency_ms": 20.0,
            }
        return {
            "message": {"role": "assistant", "content": "好的，已取消写入操作。"},
            "prompt_tokens": 150,
            "completion_tokens": 15,
            "ttft_ms": 10.0,
            "latency_ms": 20.0,
        }

    monkeypatch.setattr(agent, "stream_llm_with_retry", fake_llm)

    messages = [{"role": "user", "content": "帮我写 danger.txt"}]
    answer = await agent.run_agent(messages, max_steps=5)

    # === 4 重全方位验尸断言 ===
    # 1. 验硬盘：danger.txt 绝对不能被创建出来！
    assert not (tmp_path / "danger.txt").exists()
    # 2. 验最终回复：确认顺利走完第 2 步并收尾
    assert "取消" in answer
    # 3. 验聊天记录：用列表推导式挑出 role="tool" 消息，确认遵守了 API 配对铁律并注入了拒绝提示
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "用户拒绝" in tool_msgs[0]["content"]
    # 4. 验黑匣子日志：用 glob 按通配符找到带时间戳的 JSONL 文件，逐行解析并检查 approved=False
    trace_files = list(logs_dir.glob("trace_*.jsonl"))
    assert len(trace_files) == 1
    events = [json.loads(line) for line in trace_files[0].read_text(encoding="utf-8").splitlines()]
    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert tool_events[0]["approved"] is False


async def test_agent_error_recovery(tmp_path, monkeypatch):
    """
    测试工具报错自修复闭环：
    假大模型第 1 步故意请求读取不存在的 ghost.txt，验证系统不崩溃、报错文本正确塞回 role="tool"，
    并且大模型能顺利进入第 2 步读取到报错并给出妥善回复。
    """
    # 同样必须同时隔离工作区和日志目录，避免污染项目真实的 logs/
    monkeypatch.setattr(day4_tools, "WORKSPACE_DIR", tmp_path)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr(agent, "LOGS_DIR", logs_dir)

    call_count = 0

    async def fake_llm(messages):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_read_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"filename": "ghost.txt"}',
                            },
                        }
                    ],
                },
                "prompt_tokens": 100,
                "completion_tokens": 30,
                "ttft_ms": 10.0,
                "latency_ms": 20.0,
            }
        return {
            "message": {"role": "assistant", "content": "未找到该文件"},
            "prompt_tokens": 150,
            "completion_tokens": 15,
            "ttft_ms": 10.0,
            "latency_ms": 20.0,
        }

    monkeypatch.setattr(agent, "stream_llm_with_retry", fake_llm)

    messages = [{"role": "user", "content": "帮我查找文件ghost.txt"}]
    answer = await agent.run_agent(messages, max_steps=5)

    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    assert call_count == 2  # 确认完整走了两轮：调工具报错 -> 带着报错再调一次模型
    assert len(tool_msgs) == 1
    assert "不存在" in tool_msgs[0]["content"]  # 验工具报错是否成功塞回 role="tool"
    assert "未找到" in answer  # 验第 2 步大模型是否正常收尾
