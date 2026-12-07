# loopsmith

A coding agent built from scratch in plain Python, with no agent framework: a model, four tools and a loop. It exists to learn how agents work, what they cost and how they fail.

## How it works

The whole agent is `run_turn` in [`agent_local.py`](agent_local.py):

1. Send the conversation and the list of tools to the model.
2. If the model asks for tools, run them and add their results to the conversation.
3. Repeat until the model answers in plain text.

The model remembers nothing between calls. The conversation list is the agent's only memory, so every call sends all of it again. Most of what follows exists to keep that conversation small and the agent safe.

## Features

| Feature | What it does |
| --- | --- |
| Tools | `read_file` reads a whole small file, or only lines `start` to `end`; a big file comes back in parts with a header such as `[lines 1-188 of 572; read more with start=189]`, instead of being cut off silently. It reads anywhere except places that may hold secrets: `~/.ssh`, `~/.aws`, `~/.config`, `~/.gnupg`, `~/.kube`, Keychains, `~/Documents/GitHub` (work repos), `.netrc`, and any `.env`, `.pem` or `.key` file (`.env.example` is fine). `search` finds a regular expression in text files, like `grep -rn` but in plain Python, so it needs no shell, sandbox or approval; it skips the same secret places. `web_search` and `web_fetch` use Ollama's web API with the same key; `web_fetch` opens only URLs from search results, links on a fetched page, or your own messages, never one the model wrote. `write_file` and `edit_file` only write inside the working folder. `run_bash` runs reading commands (`ls`, `cat`, `grep`, `find`, `sed -n`, `git status/diff/log`) and `python`/`pytest` at once, inside a macOS sandbox with no network, no writes outside the working folder or into `.git`, and no reading the contents of the secret places (their names stay visible, so `ls` and pytest work). Every command runs without environment variables whose names contain KEY, TOKEN, SECRET, PASSWORD or CREDENTIAL. Anything else goes to a reviewer: a second model call, told that every needless question trains you to approve without reading. It runs the command in the sandbox, tells the agent a way that needs no approval, or, only when nothing else works, asks you and says why. |
| `edit_file` | Replaces exact text that must appear once, or every match with `replace_all`. |
| Output cap | Cuts each tool result at 10,000 characters. |
| Compaction | Past 200,000 characters of conversation (about 60,000 tokens of code), old tool output is replaced by a one-line stub, oldest first, down to half that; the next trim waits until the conversation has grown by another 100,000. Trimming keeps the conversation inside the model's limit; it is not a saving, because every trim breaks the prompt cache. Past 150,000 characters of earlier tasks, those tasks are replaced by a model-written summary. |
| Budget | Stops a task after 50 model calls or 200,000 full-price tokens (uncached input plus output; cached input costs far less, so it doesn't count). Say "continue" to keep going. |
| Token totals | Each task ends with one line of calls, input tokens (cached) and output tokens. |
| Browser UI | A local page with the same loop, plus Approve and Decline buttons. It listens on 127.0.0.1 and needs a random token from its URL. |

The limits are constants at the top of `agent_local.py`.

## Setup

Requires Python 3.9 or later and the `openai` package.

```bash
pip install openai
cp .env.example .env   # then fill in AGENT_API_KEY and AGENT_MODEL
```

It defaults to Ollama Cloud (`https://ollama.com/v1`). Any OpenAI-compatible endpoint works through `AGENT_BASE_URL`. To list Ollama's model IDs:

```bash
curl -s https://ollama.com/v1/models -H "Authorization: Bearer $AGENT_API_KEY"
```

`.env` is gitignored. `run.sh` loads it for the agent's process only, so the key never lands in your shell.

## Run

```bash
./run.sh                                     # in the terminal
./run.sh web                                 # in a browser tab
AGENT_MODEL=kimi-k3.1-pro ./run.sh web       # another model for one run
AGENT_DIR=~/code/my-project ./run.sh web     # another working folder
```

The agent works in `out/` (gitignored) unless `AGENT_DIR` says otherwise, and the startup line names the folder it can write in. `run.sh` also refuses any folder under `~/Documents/GitHub`, where I keep work repos.

Two things stay your job:

- **Read before you approve.** Commands you approve run outside the sandbox, with your permissions.
- **Reads are limited only around secrets.** Anything else the agent reads, with `read_file` or a command like `cat`, is sent to the model provider. Secrets kept somewhere other than the places listed above are not protected.
- **Web text is untrusted.** Pages can contain instructions aimed at the agent. Results are marked as data, and fetches are limited so the model can't send what it has read to a URL of its choosing, but search queries still go to Ollama's search service.

## Tests

```bash
python3 -m pytest test_tools.py test_web.py
```

The tests use fake models, so they need no API key and cost nothing. Name the files: a bare `pytest` also collects the deliberately failing tests in `tasks/cart/`.

## Comparing models

[`tasks/cart/`](tasks/cart) holds a small shopping-cart module with 6 bugs. Its tests catch 4; the other 2 are only described in its docstrings, and a grader checks them separately.

```bash
tasks/cart/reset.sh            # fresh out/ with the buggy files; prints the prompt
./run.sh web                   # paste the prompt
python3 tasks/cart/check.py    # COMPLETED only if every check passes
```

Results on Ollama Cloud, December 2026, two runs per model:

| Model | Completed | Calls (avg) | Input tokens (avg, cached) | Output tokens (avg) | Cost per task |
| --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash | 2 of 2 | 6 | 11,000 (80%) | 1,300 | $0.0011 (off-peak) |
| Kimi K3.1 Pro | 2 of 2 | 7.5 | 14,500 (81%) | 1,300 | $0.021 |

Both models fixed every bug, so on this task the cheaper model wins on cost per completed task. A harder task is needed to compare their quality.

## What I learned

- **Re-sending the conversation is the cost.** Caching makes most of it cheap; old tool output and output tokens drive the bill.
- **Each trim of old output breaks the cache.** Cached input costs 10 to 50 times less than uncached (Kimi K3.1 Pro and DeepSeek V4.1 Flash), so trim rarely and in big pieces.
- **Measure cost per completed task, not per token.** Grade the result with a checker, then divide the cost by the successes.
- **Models keep going after the task is done, explain themselves after the fact and pick the most convenient tool.** A budget, a checker and tools that fit the job matter more than prompts.

## Files

| File | What it is |
| --- | --- |
| `agent_local.py` | The agent: tools, loop, compaction and budget, with a terminal interface |
| `web.py` | The browser interface for the same loop |
| `run.sh` | Launcher: loads `.env`, picks the model and the working folder |
| `test_tools.py`, `test_web.py` | Tests with fake models |
| `tasks/cart/` | The model comparison task and its grader |
| `agent.py` | An earlier version of the loop on the Anthropic SDK, with three tools and none of the later features |
| `.env.example` | Template for `.env` |
