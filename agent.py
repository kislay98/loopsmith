"""
A minimal coding agent, from scratch. No frameworks.

    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    python agent.py

The whole idea: send the conversation + tool list to the model.
If it asks for a tool, run it, append the result, call the model again.
Repeat until it answers in plain text.
"""

import json
import os
import subprocess

import anthropic

MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
MAX_OUTPUT = 10_000  # chars of tool output to send back; protects the context window

client = anthropic.Anthropic()

SYSTEM = (
    "You are a coding agent working in the user's current directory. "
    "Use the tools to read, write and run things. Prefer reading before editing. "
    "When the task is done, reply with a short summary."
)

# ---------------------------------------------------------------- tools

TOOLS = [
    {
        "name": "read_file",
        "description": "Read a text file and return its contents.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative file path"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a text file with the given content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_bash",
        "description": "Run a shell command in the current directory. Returns stdout, stderr and exit code.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
]


def read_file(path: str) -> str:
    with open(path) as f:
        return f.read()


def write_file(path: str, content: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"


def run_bash(command: str) -> str:
    # Human in the loop: the one guardrail you shouldn't skip on day one.
    if input(f"\n  run `{command}`? [y/N] ").strip().lower() != "y":
        return "User declined to run this command."
    p = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=120)
    return f"exit={p.returncode}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}"


IMPLEMENTATIONS = {"read_file": read_file, "write_file": write_file, "run_bash": run_bash}


def execute(block) -> dict:
    """Run one tool_use block and package the result as a tool_result block."""
    print(f"  → {block.name}({json.dumps(block.input)[:120]})")
    try:
        output, is_error = IMPLEMENTATIONS[block.name](**block.input), False
    except Exception as e:  # errors go back to the model; it can often recover
        output, is_error = f"{type(e).__name__}: {e}", True
    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": output[:MAX_OUTPUT],
        "is_error": is_error,
    }


# ---------------------------------------------------------------- the loop

def run_turn(messages: list) -> None:
    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        u = getattr(response, "usage", None)
        if u:  # watch the input side grow as the conversation does
            print(f"  [{u.input_tokens} in, {getattr(u, 'cache_read_input_tokens', 0) or 0} cached / {u.output_tokens} out]")

        for block in response.content:
            if block.type == "text" and block.text.strip():
                print(f"\nagent: {block.text}")

        if response.stop_reason != "tool_use":
            return  # model is done with this turn

        results = [execute(b) for b in response.content if b.type == "tool_use"]
        messages.append({"role": "user", "content": results})


def main() -> None:
    messages: list = []
    print(f"agent ready ({MODEL}). Ctrl-C to quit.")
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
