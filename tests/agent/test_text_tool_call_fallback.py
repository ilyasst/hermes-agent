"""Tests for FORK-LOCAL plain-text tool-call fallback (#33).

Covers:
  - Unit behavior of ``agent.conversation_loop._parse_plain_text_tool_call``:
    accepting exact single-object JSON calls with ``args`` / ``arguments`` /
    ``parameters`` (with or without one optional surrounding Markdown fence),
    preserving the adapter tool-call shape with a fresh id, and refusing
    every malformed / extra-text / multi-object / extra-key / non-object-args /
    unknown-tool shape.
  - Logging contract: conversion logs the tool name only, never arguments.
  - Config default and opt-out (``agent.text_tool_call_fallback``).
  - End-to-end ``AIAgent.run_conversation`` loop tests against an in-process
    OpenAI-compatible mock server: converted text call executes once through
    the normal path, feeds its result back, and returns the follow-up final
    answer; refused shapes, unknown tools, structured calls, and switch-off
    preserve existing behavior.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_ENABLED_TOOLS = frozenset({"terminal", "todo", "read_file"})


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    captured_requests: list = []
    response_queue: list = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length).decode())
        type(self).captured_requests.append(req)
        is_stream = req.get("stream") is True
        if type(self).response_queue:
            resp = type(self).response_queue.pop(0)
        else:
            resp = _text_resp("FINAL")
        msg = resp["choices"][0]["message"]
        finish_reason = resp["choices"][0].get("finish_reason", "stop")
        if is_stream:
            content = msg.get("content") or ""
            tcs = msg.get("tool_calls")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {
                    "id": "m",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                }
            ]
            if content:
                chunks.append(
                    {
                        "id": "m",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": content},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            if tcs:
                for ti, tc in enumerate(tcs):
                    chunks.append(
                        {
                            "id": "m",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": ti,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": {
                                                    "name": tc["function"]["name"],
                                                    "arguments": tc["function"]["arguments"],
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
            chunks.append(
                {
                    "id": "m",
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": finish_reason}
                    ],
                }
            )
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            body = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *args, **kwargs):
        pass


def _text_resp(text: str) -> dict:
    return {
        "id": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _structured_tc_resp(name: str, args: str, content: str = "") -> dict:
    return {
        "id": "m",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": "call_existing_1",
                            "type": "function",
                            "function": {"name": name, "arguments": args},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


@pytest.fixture()
def agent_env():
    _MockOpenAIHandler.captured_requests = []
    _MockOpenAIHandler.response_queue = []
    srv = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    test_home = tempfile.mkdtemp(prefix="hermes_e2e_33_")
    os.makedirs(os.path.join(test_home, ".hermes"))
    prev_home = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = os.path.join(test_home, ".hermes")

    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key",
        base_url=f"http://127.0.0.1:{port}/v1",
        provider="openai-compat",
        model="test-model",
        max_iterations=10,
        enabled_toolsets=[],
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        save_trajectories=False,
        platform="cli",
    )
    agent.valid_tool_names = {"todo", "terminal", "read_file"}

    try:
        yield agent, _MockOpenAIHandler
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(test_home, ignore_errors=True)
        if prev_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = prev_home


def _chat_requests(handler) -> list[dict]:
    return [req for req in handler.captured_requests if "messages" in req]


def _tool_messages(handler) -> list[dict]:
    out = []
    for req in _chat_requests(handler):
        for msg in req.get("messages", []):
            if msg.get("role") == "tool":
                out.append(msg)
    return out


# ── Unit tests: parser contract ─────────────────────────────────────────


@pytest.mark.parametrize("arg_key", ["args", "arguments", "parameters"])
@pytest.mark.parametrize(
    "wrapper",
    [
        "{payload}",
        "  \n{payload}\n  ",
        "```\n{payload}\n```",
        "```json\n{payload}\n```",
        "```JSON  \r\n{payload}\r\n```",
    ],
)
def test_parse_accepts_valid_shapes(arg_key, wrapper):
    from agent.conversation_loop import _parse_plain_text_tool_call

    args_obj = {"command": "echo hi", "note": "café"}
    payload = json.dumps({"name": "terminal", arg_key: args_obj}, ensure_ascii=False)
    text = wrapper.format(payload=payload)

    result = _parse_plain_text_tool_call(text, _ENABLED_TOOLS)
    assert result is not None
    tc, remaining = result
    assert remaining == ""
    assert isinstance(tc.id, str) and tc.id.strip()
    assert tc.type == "function"
    assert tc.function.name == "terminal"
    assert json.loads(tc.function.arguments) == args_obj
    assert "café" in tc.function.arguments


def test_parse_generates_fresh_ids():
    from agent.conversation_loop import _parse_plain_text_tool_call

    text = '{"name":"terminal","args":{"command":"true"}}'
    first = _parse_plain_text_tool_call(text, _ENABLED_TOOLS)
    second = _parse_plain_text_tool_call(text, _ENABLED_TOOLS)
    assert first is not None and second is not None
    assert first[0].id != second[0].id


def test_parse_accepts_empty_args_object():
    from agent.conversation_loop import _parse_plain_text_tool_call

    result = _parse_plain_text_tool_call('{"name":"todo","args":{}}', _ENABLED_TOOLS)
    assert result is not None
    tc, remaining = result
    assert tc.function.name == "todo"
    assert json.loads(tc.function.arguments) == {}
    assert remaining == ""


def test_parse_strips_leading_think_block_and_preserves_arg_xml():
    from agent.conversation_loop import _parse_plain_text_tool_call

    text = (
        "<think>Let me inspect the marker.</think>\n"
        '{"name":"terminal","args":{"command":"echo \'<tool_call>hi</tool_call>\'"}}'
    )
    result = _parse_plain_text_tool_call(text, _ENABLED_TOOLS)
    assert result is not None
    tc, remaining = result
    assert tc.function.name == "terminal"
    assert json.loads(tc.function.arguments) == {
        "command": "echo '<tool_call>hi</tool_call>'"
    }
    assert "<tool_call>" not in remaining
    assert "<think>Let me inspect the marker.</think>" in remaining


@pytest.mark.parametrize(
    "bad_text",
    [
        None,
        "",
        "   \n\t  ",
        "Here is the call:\n" '{"name":"terminal","args":{"command":"ls"}}',
        '{"name":"terminal","args":{"command":"ls"}}\nDone.',
        'Here:\n```json\n{"name":"terminal","args":{"command":"ls"}}\n```',
        '```json\n{"name":"terminal","args":{"command":"ls"}}\n```\nDone.',
        '{"name":"terminal","args":{"command":"a"}}{"name":"terminal","args":{"command":"b"}}',
        '{"name":"terminal","args":{"command":"a"}}\n{"name":"terminal","args":{"command":"b"}}',
        '```json\n{"name":"terminal","args":{"command":"a"}}\n```\n```json\n{"name":"terminal","args":{"command":"b"}}\n```',
        '```\n```json\n{"name":"terminal","args":{"command":"a"}}\n```\n```',
        '{"name":"terminal","args":{"command":"a"},"extra":true}',
        '{"name":"terminal","args":{"command":"a"},"arguments":{"command":"a"}}',
        '{"name":"terminal","input":{"command":"a"}}',
        '{"name":"terminal","params":{"command":"a"}}',
        '{"name":"terminal","args":["ls"]}',
        '{"name":"terminal","args":"ls"}',
        '{"name":"terminal","args":null}',
        '{"name":"terminal","args":42}',
        '{"name":"terminal","args":true}',
        '{"name":123,"args":{"command":"ls"}}',
        '{"name":null,"args":{"command":"ls"}}',
        '{"name":"","args":{"command":"ls"}}',
        '{"name":"unknown_tool","args":{"command":"ls"}}',
        '{"name":" terminal ","args":{"command":"ls"}}',
        '{"name":"bad","name":"terminal","args":{"command":"ls"}}',
        '{"name":"terminal","args":{"command":"a"},"args":{"command":"b"}}',
        '{"name":"terminal","args":{"command":"a",}}',
        '["terminal", {"command":"a"}]',
        '"{\\"name\\":\\"terminal\\",\\"args\\":{\\"command\\":\\"a\\"}}"',
        '<tool_call>{"name":"terminal","args":{"command":"a"}}</tool_call>',
        "<think>reasoning</think>\nDone: "
        '{"name":"terminal","args":{"command":"ls"}}',
    ],
)
def test_parse_refuses_invalid_or_disallowed_shapes(bad_text):
    from agent.conversation_loop import _parse_plain_text_tool_call

    assert _parse_plain_text_tool_call(bad_text, _ENABLED_TOOLS) is None


def test_parse_refuses_when_no_tools_enabled():
    from agent.conversation_loop import _parse_plain_text_tool_call

    text = '{"name":"terminal","args":{"command":"ls"}}'
    assert _parse_plain_text_tool_call(text, frozenset()) is None


# ── Config default & opt-out ────────────────────────────────────────────


def test_config_default_and_opt_out():
    from hermes_cli.config import DEFAULT_CONFIG
    from run_agent import AIAgent

    assert DEFAULT_CONFIG["agent"]["text_tool_call_fallback"] is True

    with patch("hermes_cli.config.load_config", return_value={}):
        default_agent = AIAgent(
            api_key="test-key",
            base_url="https://example.invalid/v1",
            provider="openai-compat",
            model="test-model",
            enabled_toolsets=[],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            save_trajectories=False,
            platform="cli",
        )
    assert default_agent._text_tool_call_fallback is True

    with patch(
        "hermes_cli.config.load_config",
        return_value={"agent": {"text_tool_call_fallback": False}},
    ):
        agent = AIAgent(
            api_key="test-key",
            base_url="https://example.invalid/v1",
            provider="openai-compat",
            model="test-model",
            enabled_toolsets=[],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            save_trajectories=False,
            platform="cli",
        )
    assert agent._text_tool_call_fallback is False


# ── End-to-end conversation loop tests ──────────────────────────────────


@pytest.mark.parametrize("arg_key", ["args", "arguments", "parameters"])
@pytest.mark.parametrize("fenced", [False, True])
def test_loop_executes_text_tool_call_and_returns_second_reply(
    agent_env, caplog, arg_key, fenced
):
    agent, handler = agent_env
    secret_sentinel = "SECRET_ARG_SENTINEL_9f3c2a"
    payload = json.dumps(
        {
            "name": "todo",
            arg_key: {"todos": [{"id": "1", "content": secret_sentinel, "status": "pending"}]},
        }
    )
    first_reply = f"```json\n{payload}\n```" if fenced else payload

    handler.response_queue.append(_text_resp(first_reply))
    handler.response_queue.append(_text_resp("All done."))

    executed = []
    orig_exec = agent._execute_tool_calls

    def spy_exec(assistant_message, messages, effective_task_id, api_call_count):
        executed.append(
            [
                (tc.id, tc.type, tc.function.name, tc.function.arguments)
                for tc in assistant_message.tool_calls
            ]
        )
        return orig_exec(assistant_message, messages, effective_task_id, api_call_count)

    agent._execute_tool_calls = spy_exec

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        result = agent.run_conversation("track it", conversation_history=[], task_id="t")

    assert result["final_response"] == "All done."
    assert len(_chat_requests(handler)) == 2
    assert len(executed) == 1
    assert len(executed[0]) == 1
    tc_id, tc_type, tc_name, tc_args = executed[0][0]
    assert isinstance(tc_id, str) and tc_id.strip()
    assert tc_type == "function"
    assert tc_name == "todo"
    assert json.loads(tc_args) == {
        "todos": [{"id": "1", "content": secret_sentinel, "status": "pending"}]
    }

    # Tool result was fed back into the second model request.
    assert len(_tool_messages(handler)) == 1
    assert _tool_messages(handler)[0]["tool_call_id"] == tc_id

    # Assistant turn in history has cleared visible content (no raw JSON leaked).
    assistant_msgs = [m for m in result["messages"] if m.get("role") == "assistant"]
    assert assistant_msgs[0]["content"] == ""
    assert assistant_msgs[0]["tool_calls"][0]["function"]["name"] == "todo"
    assert assistant_msgs[0]["tool_calls"][0]["id"] == tc_id

    # Logged exactly one conversion line naming the tool, never the arguments.
    conv_logs = [
        rec.getMessage()
        for rec in caplog.records
        if "plain-text tool call" in rec.getMessage().lower()
    ]
    assert len(conv_logs) == 1
    assert "todo" in conv_logs[0]
    assert secret_sentinel not in conv_logs[0]


def test_loop_refused_shape_stays_final_answer(agent_env):
    agent, handler = agent_env
    raw = 'Example payload:\n{"name":"todo","args":{}}'
    handler.response_queue.append(_text_resp(raw))

    result = agent.run_conversation("do it", conversation_history=[], task_id="t")

    assert result["final_response"] == raw
    assert len(_chat_requests(handler)) == 1
    assert _tool_messages(handler) == []


def test_loop_unknown_tool_stays_final_answer(agent_env):
    agent, handler = agent_env
    raw = '{"name":"not_enabled_tool","args":{"x":1}}'
    handler.response_queue.append(_text_resp(raw))

    result = agent.run_conversation("do it", conversation_history=[], task_id="t")

    assert result["final_response"] == raw
    assert len(_chat_requests(handler)) == 1
    assert _tool_messages(handler) == []


def test_loop_switch_off_keeps_text_as_final_answer(agent_env):
    agent, handler = agent_env
    agent._text_tool_call_fallback = False
    raw = '{"name":"todo","args":{}}'
    handler.response_queue.append(_text_resp(raw))

    result = agent.run_conversation("do it", conversation_history=[], task_id="t")

    assert result["final_response"] == raw
    assert len(_chat_requests(handler)) == 1
    assert _tool_messages(handler) == []


def test_loop_leaves_existing_structured_tool_calls_unchanged(agent_env):
    agent, handler = agent_env
    raw_content = '{"name":"terminal","args":{"command":"should-not-run"}}'
    handler.response_queue.append(
        _structured_tc_resp("todo", "{}", content=raw_content)
    )
    handler.response_queue.append(_text_resp("Done."))

    executed = []
    orig_exec = agent._execute_tool_calls

    def spy_exec(assistant_message, messages, effective_task_id, api_call_count):
        executed.append(
            [(tc.id, tc.function.name) for tc in assistant_message.tool_calls]
        )
        return orig_exec(assistant_message, messages, effective_task_id, api_call_count)

    agent._execute_tool_calls = spy_exec

    result = agent.run_conversation("do it", conversation_history=[], task_id="t")

    assert result["final_response"] == "Done."
    assert executed == [[("call_existing_1", "todo")]]


def test_converted_call_drops_replayed_output_text_but_keeps_reasoning():
    # The Responses transport keeps the raw output-text items and replays them;
    # once the text is a tool call, it must not come back as a visible answer.
    from agent.conversation_loop import _apply_text_tool_call, _parse_plain_text_tool_call
    from agent.transports.types import NormalizedResponse

    text = '{"name":"todo","args":{"todos":[]}}'
    message = NormalizedResponse(
        content=text, tool_calls=None, finish_reason="stop",
        provider_data={
            "codex_message_items": [{"type": "message", "phase": "final_answer",
                                     "content": [{"type": "output_text", "text": text}]}],
            "codex_reasoning_items": [{"type": "reasoning", "id": "rs_1"}],
        },
    )
    parsed = _parse_plain_text_tool_call(text, {"todo"})
    assert parsed is not None
    _apply_text_tool_call(message, *parsed)
    assert message.codex_message_items is None
    assert message.provider_data["codex_reasoning_items"] == [{"type": "reasoning", "id": "rs_1"}]
    assert [tc.function.name for tc in message.tool_calls] == ["todo"]
    assert not message.content


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_parse_refuses_non_standard_json_constants(constant):
    from agent.conversation_loop import _parse_plain_text_tool_call

    assert _parse_plain_text_tool_call('{"name":"todo","args":{"x":%s}}' % constant, {"todo"}) is None
