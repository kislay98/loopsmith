"""
A minimal coding agent, from scratch, for any OpenAI-compatible endpoint.
Default: Ollama Cloud (https://ollama.com/v1).

    pip install openai
    set -a; source .env; set +a      # AGENT_API_KEY, AGENT_MODEL (see .env.example)
    python agent_local.py

The whole idea: send the conversation + tool list to the model.
If it asks for a tool, run it, append the result, call the model again.
Repeat until it answers in plain text.
"""

import json
import os
import subprocess
import sys

from openai import OpenAI

BASE_URL = os.environ.get("AGENT_BASE_URL", "https://ollama.com/v1")
MODEL = os.environ.get("AGENT_MODEL", "")
MAX_OUTPUT = 10_000  # chars of tool output sent back; protects the context window
# chars of conversation; above this, old tool output gets trimmed. High on purpose: cached input is
# ~50x cheaper than uncached, and each trim breaks the cache, so small trims cost more than they save.
COMPACT_AT = 100_000
KEEP_RECENT = 3  # the newest tool results of the current task are never trimmed
MAX_STEPS = 25  # model calls per task; then the loop stops and hands back to you
# Full-price tokens per task: uncached input + output. Cached input is left out because it costs
# 10-50x less; counting it stopped a $0.025 task three times.
MAX_TOKENS = 200_000
SUMMARIZE_AT = 150_000  # chars of earlier tasks, after trimming; above this they become a summary

client = None  # created in main() once the env is checked

SYSTEM = (
    "You are a coding agent working in the user's current directory. "
    "Use the tools to read, write and run things. Prefer reading before editing. "
    "When the task is done, reply with a short summary."
)

# ---------------------------------------------------------------- tools


def tool(name, description, flags=None, **params):
    """Build an OpenAI-style function definition. params are required strings; flags are optional booleans."""
    properties = {k: {"type": "string", "description": v} for k, v in params.items()}
    properties |= {k: {"type": "boolean", "description": v} for k, v in (flags or {}).items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(params)},
        },
    }


TOOLS = [
    tool("read_file", "Read a text file and return its contents.", path="Relative file path"),
    tool("write_file", "Create or overwrite a text file.", path="Relative file path", content="Full file content"),
    tool("edit_file", "Change an existing file by replacing exact text. old_text must appear exactly once "
         "(include enough surrounding lines to make it unique) unless replace_all is true. Prefer this to "
         "write_file or shell scripts for changing files.",
         flags={"replace_all": "Replace every occurrence of old_text, e.g. to rename something. Default false."},
         path="Relative file path", old_text="Exact text to replace, including whitespace", new_text="Replacement text"),
    tool("run_bash", "Run a shell command in the current directory. Returns stdout, stderr and exit code.",
         command="The shell command"),
]


def inside(path: str) -> str:
    """Resolve path and refuse anything outside the working directory.
    Writes and edits don't ask for approval, so this is their guardrail (run_bash has the y/N prompt instead)."""
    root = os.path.realpath(os.getcwd())
    full = os.path.realpath(path)  # follows .. and symlinks, so neither can escape
    if os.path.commonpath([root, full]) != root:
        raise PermissionError(f"{path} is outside the working directory {root}. Only files inside it can be changed.")
    return full


def read_file(path: str) -> str:
    # Deliberately unrestricted: reads can go anywhere, without asking. Whatever is read is sent to the model.
    with open(path) as f:
        return f.read()


def write_file(path: str, content: str) -> str:
    full = inside(path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"


def edit_file(path: str, old_text: str, new_text: str, replace_all=False) -> str:
    if not old_text:
        raise ValueError("old_text is empty. Give the exact text to replace.")
    full = inside(path)
    with open(full) as f:
        text = f.read()
    count = text.count(old_text)
    if count == 0:
        raise ValueError(f"old_text not found in {path}. Read the file and copy the text exactly.")
    # Models sometimes send "false" as a string, which is truthy, so only true or "true" counts.
    if count > 1 and replace_all not in (True, "true"):  # refuse rather than guess which one was meant
        raise ValueError(f"old_text appears {count} times in {path}. "
                         "Include more surrounding lines, or set replace_all to change every one.")
    with open(full, "w") as f:
        f.write(text.replace(old_text, new_text))
    return f"Edited {path}: replaced {count}"


def run_bash(command: str) -> str:
    # Human in the loop: the one guardrail you shouldn't skip on day one.
    if input(f"\n  run `{command}`? [y/N] ").strip().lower() != "y":
        return "User declined to run this command."
    p = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=120)
    return f"exit={p.returncode}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}"


IMPLEMENTATIONS = {"read_file": read_file, "write_file": write_file, "edit_file": edit_file, "run_bash": run_bash}


def execute(call) -> dict:
    """Run one tool call and package the result as a role=tool message."""
    name, raw_args = call.function.name, call.function.arguments
    print(f"  → {name}({raw_args[:120]})")
    try:
        # Models sometimes emit broken JSON or invent tools. Report it; don't crash.
        output = IMPLEMENTATIONS[name](**json.loads(raw_args or "{}"))
    except Exception as e:
        output = f"ERROR {type(e).__name__}: {e}"
    return {"role": "tool", "tool_call_id": call.id, "content": output[:MAX_OUTPUT]}


spent: dict = {}  # this task's usage: run_turn clears it, print_usage adds every call to it


def print_usage(response) -> None:
    """Token counts per call: watch the input side grow as the conversation does."""
    u = getattr(response, "usage", None)
    if not u:
        return
    details = getattr(u, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", None) if details else None) or 0
    for key, n in (("calls", 1), ("input", u.prompt_tokens), ("cached", cached), ("output", u.completion_tokens)):
        spent[key] = spent.get(key, 0) + n
    cached_txt = f", {cached} cached" if cached else ""
    print(f"  [{u.prompt_tokens} in{cached_txt} / {u.completion_tokens} out]")


def print_total() -> None:
    """One line per task with everything it used, for comparing models."""
    if spent.get("calls"):
        print(f"  [task total: {spent['calls']} calls, {spent['input']:,} in "
              f"({spent['cached']:,} cached) / {spent['output']:,} out]")


# ---------------------------------------------------------------- the loop


def compact(messages: list) -> None:
    """Once the conversation is big, swap old, large tool outputs for a one-line stub.
    It only edits messages when there is something new to trim: every edit makes the
    provider's prompt cache miss from that message on, so trimming a little every call costs more."""
    if len(json.dumps(messages)) < COMPACT_AT:
        return
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
    current = [i for i, m in enumerate(messages) if m["role"] == "tool" and i > last_user]
    keep = set(current[-KEEP_RECENT:])  # the model may still be working from these
    trimmed = 0
    for i, m in enumerate(messages):
        if m["role"] == "tool" and i not in keep and len(m["content"]) > 500:
            trimmed += len(m["content"])
            m["content"] = f"[trimmed: {len(m['content']):,} chars of old tool output. Run the tool again if you need it.]"
    if trimmed:
        print(f"  [compacted: trimmed {trimmed:,} chars of old tool output]")


SUMMARY_PROMPT = (
    "Summarise the conversation below so the work can continue without it. Keep what the user asked for, "
    "what was done (files created or changed, with paths), decisions and why, errors that still matter, "
    "and anything unfinished. Be brief and factual.\n\n"
)


def summarize(messages: list) -> None:
    """Replace the earlier tasks with a short model-written summary.
    Rare by design: the earlier tasks only change when you send a message, so this runs at most
    once per message, only when they are still big after trimming, and the summary is small."""
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
    old = messages[1:last_user]  # [0] is the system prompt; the current task stays as it is
    if len(json.dumps(old)) < SUMMARIZE_AT:
        return
    transcript = "\n\n".join(
        f"{m['role']}: {m.get('content') or ''}"
        + "".join(f"\n  → {c['function']['name']}({c['function']['arguments']})" for c in m.get("tool_calls", []))
        for m in old
    )
    # Sent as plain text with no tools: the summariser can't call tools, and no request/result pair gets split.
    response = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": SUMMARY_PROMPT + transcript}])
    print_usage(response)
    summary = response.choices[0].message.content
    if summary and summary.strip():  # an empty reply would lose the history, so keep it instead
        messages[1:last_user] = [{"role": "user", "content": f"Summary of the earlier conversation:\n{summary}"}]
        print(f"  [summarised {len(old)} earlier messages into {len(summary):,} chars]")


def run_turn(messages: list) -> None:
    spent.clear()  # the budget and the task total start fresh with every message you send
    steps = 0
    while True:
        # Full-price tokens so far, including any summary call.
        tokens = spent.get("input", 0) - spent.get("cached", 0) + spent.get("output", 0)
        if steps >= MAX_STEPS or tokens >= MAX_TOKENS:
            # Stop before the next call; the conversation is kept, so "continue" picks it up.
            print_total()
            print(f'\n  [budget reached: {steps} calls, {tokens:,} full-price tokens. Say "continue" to keep going.]')
            return
        compact(messages)
        summarize(messages)  # usually does nothing: it only calls the model when earlier tasks are big
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        steps += 1
        print_usage(response)
        msg = response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if msg.content and msg.content.strip():
            print(f"\nagent: {msg.content}")

        # Check for tool calls directly rather than finish_reason:
        # some servers report "stop" even when the model called a tool.
        if not msg.tool_calls:
            print_total()
            return

        for call in msg.tool_calls:
            messages.append(execute(call))


def main() -> None:
    global client
    api_key = os.environ.get("AGENT_API_KEY")
    if not api_key or not MODEL:
        sys.exit("Set AGENT_API_KEY and AGENT_MODEL first (see .env.example).")
    client = OpenAI(base_url=BASE_URL, api_key=api_key)

    messages: list = [{"role": "system", "content": SYSTEM}]
    print(f"agent ready ({MODEL} @ {BASE_URL}), writing only in {os.getcwd()}. Ctrl-C to quit.")
    while True:
        try:
            user = input("\nyou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if user:
            messages.append({"role": "user", "content": user})
            run_turn(messages)


if __name__ == "__main__":
    main()
