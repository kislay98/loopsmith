"""Checks web.py against a scripted fake model: no API key, no cost.

    python3 -m pytest test_web.py
"""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace as NS

import agent_local
import web

server = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{server.server_port}"


def call(path, body=None, token=None, host=None):
    headers = {"X-Token": token or web.TOKEN, "Content-Type": "application/json"}
    if host:
        headers["Host"] = host
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE + path, data=data, headers=headers)) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def wait_for(check):
    for _ in range(100):
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def reply(content=None, tool_calls=None):
    msg = NS(content=content, tool_calls=tool_calls,
             model_dump=lambda **_: {"role": "assistant", "content": content or ""})
    return NS(choices=[NS(message=msg)], usage=None)


def test_needs_token_and_local_host():
    assert call("/?t=" + web.TOKEN) == 200
    assert call("/?t=wrong") == 403
    assert call("/events", token="wrong") == 403
    assert call("/task", {"text": "hi"}, token="wrong") == 403
    assert call("/events", host="evil.example") == 403


def test_approve_runs_the_command_once():
    # sh -c is not on the auto list, so it goes to the reviewer, which here says a human is needed.
    run = NS(id="c1", function=NS(name="run_bash", arguments=json.dumps({"command": "sh -c 'echo hi'"})))
    replies = iter([reply(tool_calls=[run]), reply(content="done")])
    reviewer = NS(choices=[NS(message=NS(content="HUMAN\nneeds a person"))], usage=None)
    # The agent's calls carry tools; the reviewer's call does not.
    agent_local.client = NS(chat=NS(completions=NS(create=lambda **kw: next(replies) if "tools" in kw else reviewer)))

    assert call("/task", {"text": "say hi"}) == 200
    wait_for(lambda: web.state["pending"])
    assert call("/answer", {"answer": "y"}) == 200
    assert call("/answer", {"answer": "y"}) == 409  # a second click can't approve anything
    wait_for(lambda: not web.state["busy"])

    texts = [e["text"] for e in web.events]
    assert "  approved" in texts and texts[-1] == "agent: done"
    assert "hi" in web.messages[-2]["content"]  # the command's output went back to the model
