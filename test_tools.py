"""Checks the file tools through execute(), so we see exactly what the model gets back, and compaction.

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


def test_compact_trims_old_big_tool_output():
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
