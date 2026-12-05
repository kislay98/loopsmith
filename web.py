"""
Browser UI for agent_local.py: the same loop and tools, but you type tasks and
approve shell commands in a browser tab instead of the terminal.

    ./run.sh web        # prints a URL and opens it in your browser

Standard library only. It listens on 127.0.0.1 and every request needs the random
token from the URL, because this server runs shell commands once you approve them.
"""

import json
import os
import queue
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from openai import OpenAI

import agent_local

TOKEN = secrets.token_urlsafe(16)
lock = threading.Lock()
events: list = []  # everything the page shows, oldest first
state = {"busy": False, "pending": False}
answers: queue.Queue = queue.Queue()  # Approve/Decline clicks for run_bash
messages: list = [{"role": "system", "content": agent_local.SYSTEM}]


def add(kind: str, text: str) -> None:
    with lock:
        events.append({"kind": kind, "text": text})


def show(*args, **_) -> None:
    """Stands in for print() inside agent_local."""
    add("log", " ".join(map(str, args)).strip("\n"))


def ask(prompt: str) -> str:
    """Stands in for input() inside agent_local: waits for a click in the page."""
    with lock:
        events.append({"kind": "ask", "text": prompt.strip().removesuffix("[y/N]").strip()})
        state["pending"] = True
    answer = answers.get()
    add("log", "  approved" if answer == "y" else "  declined")
    return answer


# agent_local looks up print/input in its own globals before the builtins,
# so this sends its terminal I/O to the page without editing agent_local.py.
agent_local.print = show
agent_local.input = ask


def work(text: str) -> None:
    try:
        messages.append({"role": "user", "content": text})
        agent_local.run_turn(messages)
    except Exception as e:  # API or network errors: show them and keep the server up
        add("log", f"ERROR {type(e).__name__}: {e}")
    finally:
        with lock:
            state["busy"] = False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):  # keep the terminal quiet
        pass

    def allowed(self, token) -> bool:
        # Host check stops DNS-rebinding sites; the token stops every other page.
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost") and secrets.compare_digest(
            (token or "").encode(), TOKEN.encode())

    def reply(self, code: int, body: str, ctype: str = "application/json") -> None:
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/" and self.allowed(query.get("t", [""])[0]):
            return self.reply(200, PAGE.replace("__TOKEN__", TOKEN), "text/html; charset=utf-8")
        if url.path == "/events" and self.allowed(self.headers.get("X-Token")):
            after = int(query.get("after", ["0"])[0])
            with lock:
                body = {"events": events[after:], "model": agent_local.MODEL, **state}
            return self.reply(200, json.dumps(body))
        self.reply(403, "forbidden", "text/plain")

    def do_POST(self):
        if not self.allowed(self.headers.get("X-Token")):
            return self.reply(403, "forbidden", "text/plain")
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        if self.path == "/task":
            text = str(data.get("text", "")).strip()
            with lock:
                if state["busy"] or not text:
                    return self.reply(409, '{"error": "agent is busy or task is empty"}')
                state["busy"] = True
                events.append({"kind": "you", "text": text})
            threading.Thread(target=work, args=(text,), daemon=True).start()
            return self.reply(200, "{}")
        if self.path == "/answer":
            with lock:
                # Accept one answer per prompt, so a double click can't pre-approve the next command.
                if not state["pending"]:
                    return self.reply(409, '{"error": "nothing is waiting for approval"}')
                state["pending"] = False
            answers.put("y" if data.get("answer") == "y" else "n")
            return self.reply(200, "{}")
        self.reply(404, "not found", "text/plain")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>loopsmith</title>
<style>
  html { background: #fff; color-scheme: light; }
  body { font: 15px/1.5 system-ui, sans-serif; color: #1a1a1a; max-width: 860px; margin: 0 auto; padding: 16px 16px 220px; }
  #log div { white-space: pre-wrap; overflow-wrap: anywhere; margin: 6px 0; }
  #log .you { background: #eef3ff; padding: 8px 12px; border-radius: 8px; margin-left: 20%; }
  #log .tool, #log .ask { font: 13px/1.4 ui-monospace, Menlo, monospace; color: #555; }
  #log .usage { font-size: 12px; color: #767676; }
  #log .ask { background: #fff4d6; color: #1a1a1a; padding: 8px 12px; border-radius: 8px; }
  footer { position: fixed; left: 0; right: 0; bottom: 0; background: #fff; border-top: 1px solid #ddd; }
  footer > div { max-width: 860px; margin: 0 auto; padding: 12px 16px; }
  #approve { display: none; gap: 8px; align-items: center; margin-bottom: 8px; }
  #status { display: block; color: #555; font-size: 13px; margin-bottom: 4px; }
  .row { display: flex; gap: 8px; align-items: flex-end; }
  textarea { flex: 1; font: inherit; padding: 8px; resize: vertical; }
  button { font: inherit; padding: 6px 14px; cursor: pointer; }
</style>
</head>
<body>
<main id="log" aria-live="polite"></main>
<footer><div>
  <div id="approve" role="alert">
    <strong>Run the command above?</strong>
    <button id="yes">Approve</button>
    <button id="no">Decline</button>
  </div>
  <label id="status" for="task">Connecting…</label>
  <div class="row">
    <textarea id="task" rows="3" placeholder="Describe a task. Enter sends, Shift+Enter adds a line."></textarea>
    <button id="send">Send</button>
  </div>
</div></footer>
<script>
const H = {"X-Token": "__TOKEN__", "Content-Type": "application/json"};
const $ = id => document.getElementById(id);
let seen = 0;

function cls(e) {
  if (e.kind !== "log") return e.kind;
  const t = e.text.trim();
  if (t.startsWith("agent:")) return "agent";
  if (t.startsWith("[")) return "usage";
  return "tool";
}

async function poll() {
  try {
    const d = await (await fetch("/events?after=" + seen, {headers: H})).json();
    for (const e of d.events) {
      const div = document.createElement("div");
      div.className = cls(e);
      div.textContent = e.text.trim();  // never innerHTML: model output is untrusted
      $("log").appendChild(div);
    }
    seen += d.events.length;
    if (d.events.length) window.scrollTo(0, document.body.scrollHeight);
    $("approve").style.display = d.pending ? "flex" : "none";
    $("task").disabled = $("send").disabled = d.busy;
    $("status").textContent = d.pending ? "Waiting for your approval"
      : d.busy ? "Agent is working…" : "Task for " + d.model;
  } catch (err) {
    $("status").textContent = "Lost the server. Is ./run.sh web still running?";
  }
  setTimeout(poll, 700);
}

async function send() {
  const text = $("task").value.trim();
  if (!text) return;
  const r = await fetch("/task", {method: "POST", headers: H, body: JSON.stringify({text})});
  if (r.ok) $("task").value = "";
}

async function answer(a) {
  $("approve").style.display = "none";
  await fetch("/answer", {method: "POST", headers: H, body: JSON.stringify({answer: a})});
}

$("task").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
$("send").onclick = send;
$("yes").onclick = () => answer("y");
$("no").onclick = () => answer("n");
poll();
</script>
</body>
</html>
"""


def main() -> None:
    api_key = os.environ.get("AGENT_API_KEY")
    if not api_key or not agent_local.MODEL:
        sys.exit("Set AGENT_API_KEY and AGENT_MODEL first (see .env.example).")
    agent_local.client = OpenAI(base_url=agent_local.BASE_URL, api_key=api_key)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # port 0: any free port
    url = f"http://127.0.0.1:{server.server_port}/?t={TOKEN}"
    print(f"agent web UI ({agent_local.MODEL}), writing only in {os.getcwd()}, at {url}\nCtrl-C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
