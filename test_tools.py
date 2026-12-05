"""Checks edit_file through execute(), so we see exactly what the model gets back.

    python3 -m pytest test_tools.py
"""

import json
from types import SimpleNamespace as NS

import agent_local


def edit(path, old, new, **flags):
    args = json.dumps({"path": str(path), "old_text": old, "new_text": new, **flags})
    return agent_local.execute(NS(id="c1", function=NS(name="edit_file", arguments=args)))["content"]


def test_edit_file(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_local, "print", lambda *_: None, raising=False)
    f = tmp_path / "a.py"
    f.write_text("x = 1\ny = 1\n")

    assert edit(f, "x = 1", "x = 2") == f"Edited {f}: replaced 1"
    assert f.read_text() == "x = 2\ny = 1\n"
    assert "not found" in edit(f, "z = 1", "z = 2")
    assert "empty" in edit(f, "", "z")
    assert "appears 2 times" in edit(f, "= ", "=")
    assert "appears 2 times" in edit(f, "= ", "=", replace_all="false")  # string "false" is not true
    assert f.read_text() == "x = 2\ny = 1\n"  # failed edits change nothing

    assert edit(f, "= ", "=", replace_all=True) == f"Edited {f}: replaced 2"
    assert f.read_text() == "x =2\ny =1\n"
