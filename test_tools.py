"""Checks the file tools through execute() (so we see exactly what the model gets back),
compaction, and the per-task budget.

    python3 -m pytest test_tools.py
"""

import json
from types import SimpleNamespace as NS

import pytest

import agent_local


def run(name, **args):
    call = NS(id="c1", function=NS(name=name, arguments=json.dumps(args)))
    return agent_local.execute(call)["content"]


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(agent_local, "print", lambda *_: None, raising=False)


def test_edit_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.py"
    f.write_text("x = 1\ny = 1\n")

    assert run("edit_file", path="a.py", old_text="x = 1", new_text="x = 2") == "Edited a.py: replaced 1"
    assert f.read_text() == "x = 2\ny = 1\n"
    assert "not found" in run("edit_file", path="a.py", old_text="z = 1", new_text="z = 2")
    assert "empty" in run("edit_file", path="a.py", old_text="", new_text="z")
    assert "appears 2 times" in run("edit_file", path="a.py", old_text="= ", new_text="=")
    # the string "false" is not true
    assert "appears 2 times" in run("edit_file", path="a.py", old_text="= ", new_text="=", replace_all="false")
    assert f.read_text() == "x = 2\ny = 1\n"  # failed edits change nothing

    assert run("edit_file", path="a.py", old_text="= ", new_text="=", replace_all=True) == "Edited a.py: replaced 2"
    assert f.read_text() == "x =2\ny =1\n"


def test_writes_stay_inside_working_dir_reads_do_not(tmp_path, monkeypatch):
    other = tmp_path / "other.txt"
    other.write_text("key")
    work = tmp_path / "work"
    work.mkdir()
    (work / "link").symlink_to(other)
    monkeypatch.chdir(work)

    for path in ["../other.txt", str(other), "link"]:  # .., absolute, symlink out
        assert run("read_file", path=path) == "key"  # reads may go anywhere
        assert "outside the working directory" in run("write_file", path=path, content="x")
        assert "outside the working directory" in run("edit_file", path=path, old_text="key", new_text="x")
    assert "outside" in run("write_file", path="../new.txt", content="x")
    assert other.read_text() == "key" and not (tmp_path / "new.txt").exists()

    assert run("write_file", path="sub/ok.txt", content="hi") == "Wrote 2 chars to sub/ok.txt"
    assert run("read_file", path="sub/ok.txt") == "hi"


def test_compact_trims_old_big_tool_output(monkeypatch):
    monkeypatch.setattr(agent_local, "COMPACT_AT", 20_000)  # the test sets its own limit
    big = "1\n" * 15_000  # 30,000 chars, like the seq dump
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task 1"},
        {"role": "tool", "tool_call_id": "a", "content": big},  # finished task: trimmed
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "task 2"},
        {"role": "tool", "tool_call_id": "b", "content": big},  # current task, recent: kept
        {"role": "tool", "tool_call_id": "c", "content": "small"},
    ]
    agent_local.compact(msgs)
    assert msgs[2]["content"].startswith("[trimmed: 30,000 chars")
    assert msgs[5]["content"] == big and msgs[6]["content"] == "small"

    before = json.dumps(msgs)
    agent_local.compact(msgs)  # nothing new to trim, so nothing changes and the cache still hits
    assert json.dumps(msgs) == before


def test_compact_leaves_small_conversations_alone():
    msgs = [{"role": "tool", "tool_call_id": "a", "content": "x" * 1000}, {"role": "user", "content": "hi"}]
    agent_local.compact(msgs)
    assert msgs[0]["content"] == "x" * 1000


def looping_client(usage=None):
    """A fake model that never stops calling a tool."""
    calls = []

    def create(**_):
        calls.append(1)
        call = NS(id="c", function=NS(name="read_file", arguments='{"path": "missing.txt"}'))
        msg = NS(content=None, tool_calls=[call], model_dump=lambda **_: {"role": "assistant", "content": ""})
        return NS(choices=[NS(message=msg)], usage=usage)

    return NS(chat=NS(completions=NS(create=create))), calls


def test_budget_stops_a_looping_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    printed = []
    monkeypatch.setattr(agent_local, "print", lambda *a: printed.append(" ".join(map(str, a))), raising=False)

    client, calls = looping_client()
    monkeypatch.setattr(agent_local, "client", client)
    monkeypatch.setattr(agent_local, "MAX_STEPS", 3)
    agent_local.run_turn([{"role": "user", "content": "go"}])
    assert len(calls) == 3 and "budget reached: 3 calls" in printed[-1]

    client, calls = looping_client(NS(prompt_tokens=60, completion_tokens=50, prompt_tokens_details=None))
    monkeypatch.setattr(agent_local, "client", client)
    monkeypatch.setattr(agent_local, "MAX_STEPS", 25)
    monkeypatch.setattr(agent_local, "MAX_TOKENS", 200)
    agent_local.run_turn([{"role": "user", "content": "go"}])
    assert len(calls) == 2 and "2 calls, 220 full-price tokens" in printed[-1]  # 110 + 110 crosses 200
    assert "[task total: 2 calls, 120 in (0 cached) / 100 out]" in printed[-2]

    # Mostly cached, like a real run: each call is 1,000 in (900 cached) / 10 out = 110 full-price tokens.
    # Counting every token would stop after 1 call; counting full-price tokens it runs 2.
    cached = NS(prompt_tokens=1000, completion_tokens=10, prompt_tokens_details=NS(cached_tokens=900))
    client, calls = looping_client(cached)
    monkeypatch.setattr(agent_local, "client", client)
    agent_local.run_turn([{"role": "user", "content": "go"}])
    assert len(calls) == 2 and "2 calls, 220 full-price tokens" in printed[-1]


def test_summarize_replaces_earlier_tasks_once(monkeypatch):
    sent, reply = [], {"text": "SUMMARY"}

    def create(messages, **_):
        sent.append(messages)
        return NS(choices=[NS(message=NS(content=reply["text"]))], usage=None)

    monkeypatch.setattr(agent_local, "client", NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(agent_local, "SUMMARIZE_AT", 1000)
    call = {"id": "a", "type": "function", "function": {"name": "write_file", "arguments": "x" * 2000}}
    history = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task 1"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
        {"role": "user", "content": "task 2"},
    ]

    reply["text"] = ""  # an empty summary must not wipe the history
    msgs = [dict(m) for m in history]
    agent_local.summarize(msgs)
    assert msgs == history

    reply["text"] = "SUMMARY"
    agent_local.summarize(msgs)
    assert [m["content"] for m in msgs] == ["s", "Summary of the earlier conversation:\nSUMMARY", "task 2"]
    assert "write_file" in sent[-1][0]["content"]  # the transcript included the tool call

    agent_local.summarize(msgs)  # earlier history is small now: no further call
    assert len(sent) == 2
