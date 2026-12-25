"""
Day 8 上下文自动压缩单元测试（test/test_compaction.py）

测试覆盖 4 个最核心的工程契约：
1. 安全切分边界：无论 keep_recent 传几，绝不会把 assistant(tool_calls) 和 role="tool" 从中间劈开；
2. 未超预算跳过：Token 没超过阈值时直接返回 False，不浪费钱调摘要接口；
3. 原地压缩 + 日志落盘：超预算后在原列表上就地瘦身、不动 system、不产生孤立 tool、JSONL 准确记录摘要 Token；
4. 情况 B 角色交替：保留区以新一轮 user 开头时，自动在摘要后垫一条 assistant 确认语，避免连续两条 user 撞车。
"""

import json
from types import SimpleNamespace

import day8_compact_agent as agent


def _make_fake_summary_response(summary_text: str = "1. 目标：测试\n2. 结论：共 168 个素数"):
    """
    用标准库 SimpleNamespace 模拟 OpenAI 返回的对象结构：
    - resp.choices[0].message.content
    - resp.usage.prompt_tokens / completion_tokens
    """
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=summary_text))],
        usage=SimpleNamespace(prompt_tokens=300, completion_tokens=80),
    )


def test_find_safe_split_index_never_splits_tool_pair():
    """测试安全切分器：哪怕初步切点刚好落在并发 tool 群中间，也必须往前退到发起它们的 assistant"""
    messages = [
        {"role": "system", "content": "sys"},  # 0
        {"role": "user", "content": "第1轮问题"},  # 1
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
            ],
        },  # 2
        {"role": "tool", "tool_call_id": "c1", "content": "搜索结果1"},  # 3
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "web_search", "arguments": "{}"}},
                {"id": "c3", "type": "function", "function": {"name": "run_python", "arguments": "{}"}},
            ],
        },  # 4（并发发起 2 个工具）
        {"role": "tool", "tool_call_id": "c2", "content": "搜索结果2"},  # 5
        {"role": "tool", "tool_call_id": "c3", "content": "计算结果3"},  # 6
        {"role": "assistant", "content": "第1轮总结"},  # 7
        {"role": "user", "content": "第2轮问题"},  # 8
    ]

    # keep_recent=3 时，初步切点是 9-3=6（正好落在第 2 个 tool 上），必须一路退回到下标 4 的 assistant！
    assert agent.find_safe_split_index(messages, keep_recent=3) == 4
    # keep_recent=4 时，初步切点是 9-4=5（落在第 1 个 tool 上），同样必须退回到下标 4！
    assert agent.find_safe_split_index(messages, keep_recent=4) == 4

    # 穷举所有 keep_recent，确保切分点永远不会落在 role="tool" 上
    for k in range(1, len(messages) + 1):
        idx = agent.find_safe_split_index(messages, keep_recent=k)
        assert idx >= 1
        if idx > 1:
            assert messages[idx]["role"] != "tool"


async def test_compact_messages_skips_when_under_budget(monkeypatch):
    """测试未超预算：不触发压缩、不调用 LLM 接口、原列表一字不动"""
    called = False

    async def fake_create(**kwargs):
        nonlocal called
        called = True
        return _make_fake_summary_response()

    monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)

    messages = [
        {"role": "system", "content": "你是测试助手"},
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好，有什么可以帮你？"},
    ]
    snapshot = list(messages)

    triggered = await agent.compact_messages(messages, max_tokens=10000, keep_recent=2)

    assert triggered is False
    assert called is False
    assert messages == snapshot


async def test_compact_messages_in_place_and_logs_trace(tmp_path, monkeypatch):
    """测试超预算压缩：验证原地瘦身、不改 system、不劈裂 tool、且正确写入 JSONL 日志"""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr(agent, "LOGS_DIR", logs_dir)

    async def fake_create(**kwargs):
        return _make_fake_summary_response("1. 目标：算素数\n2. 结论：共 168 个素数")

    monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)

    messages = [
        {"role": "system", "content": "你是测试助手"},  # 0
        {"role": "user", "content": "第1轮问题：" + "背景资料" * 30},  # 1
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "LangGraph"}'},
                }
            ],
        },  # 2
        {"role": "tool", "tool_call_id": "c1", "content": "很长的网页搜索摘要" * 80},  # 3
        {"role": "assistant", "content": "第1轮总结完成"},  # 4
        {"role": "user", "content": "第2轮：算素数"},  # 5
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "run_python", "arguments": '{"code": "print(168)"}'},
                }
            ],
        },  # 6
        {"role": "tool", "tool_call_id": "c2", "content": "退出码: 0\n标准输出:\n168"},  # 7
    ]

    original_id = id(messages)
    original_system = messages[0]
    original_len = len(messages)
    tracer = agent.TraceLogger()

    # 故意传 keep_recent=1（初步切点会落在下标 7 的 tool 上），顺便检验安全回退到下标 6！
    triggered = await agent.compact_messages(
        messages, max_tokens=200, keep_recent=1, tracer=tracer
    )

    # 1. 确认触发压缩，且是在同一个列表对象上原地修改（messages[:] = ...）
    assert triggered is True
    assert id(messages) == original_id
    assert len(messages) < original_len

    # 2. 确认 system 提示词原封不动（保住 Prompt Cache），且摘要已写入
    assert messages[0] == original_system
    assert "168 个素数" in messages[1]["content"]

    # 3. 确认压缩后的角色序列完全合法：system -> user(摘要) -> assistant(c2) -> tool(c2)
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "tool"]

    # 4. 确认 JSONL 日志准确记下了压缩事件和摘要 Token 账单
    trace_files = list(logs_dir.glob("trace_*.jsonl"))
    assert len(trace_files) == 1
    events = [json.loads(line) for line in trace_files[0].read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "context_compaction"
    assert events[0]["summary_prompt_tokens"] == 300
    assert events[0]["summary_completion_tokens"] == 80


async def test_compact_messages_inserts_ack_before_user_turn(monkeypatch):
    """测试情况 B：当保留区第一条是新一轮 user 时，自动在摘要后插入 assistant 过渡句防止双 user 撞车"""
    async def fake_create(**kwargs):
        return _make_fake_summary_response("第1轮摘要内容")

    monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)

    messages = [
        {"role": "system", "content": "你是测试助手"},  # 0
        {"role": "user", "content": "第1轮问题"},  # 1
        {"role": "assistant", "content": "第1轮超长回答" * 100},  # 2
        {"role": "user", "content": "第2轮新问题"},  # 3 ← keep_recent=2 时保留区从这里开始
        {"role": "assistant", "content": "第2轮回答"},  # 4
    ]

    triggered = await agent.compact_messages(messages, max_tokens=200, keep_recent=2)

    assert triggered is True
    roles = [m["role"] for m in messages]
    # 关键断言：摘要(user) 和 第2轮新问题(user) 之间自动垫了一条 assistant，绝不连续出现两个 user！
    assert roles == ["system", "user", "assistant", "user", "assistant"]