"""Writes the agent session that `ember session` replays: scripts/session.json.

The conversation is scripted, in session_source.json, and not recorded from a real user: a coding assistant
works on this repository through tools. What the tools return is real: files and
search results come from the commit below. The text is laid out by Qwen3's own chat
template, which drops the assistant's thinking once the user has written again, so
the replay meets the same breaks in its cached prefix that a real session would.

Needs the packages in requirements.txt and models/Qwen3-0.6B for the template.
"""

import json
import os
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

COMMIT = "76d618b"
ROOT = Path(__file__).resolve().parent.parent

SYSTEM = """You are a careful software engineer working in the user's repository through tools.

Work in small steps. Read the code before you change it, and never guess what a file contains. Find the root cause of a problem before you fix it, and make the smallest change that fixes it. After a change, run the tests that cover it and read their output. Do not weaken a test to make it pass.

Keep the style of the surrounding code: comments explain why and not what, public items have a doc comment, and errors say which file and which tensor they are about. Unsafe code needs a SAFETY comment that names the invariant it relies on.

When you finish, tell the user what you found, what you changed and what you checked, in that order and in plain sentences. If something is still uncertain, say so. Ask only when a decision is the user's to make."""


def tool(name, description, **parameters):
    properties = {k: {"type": t, "description": d} for k, (t, d) in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": [next(iter(parameters))]}
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema},
    }


TOOLS = [
    tool(
        "read_file",
        "Read a text file from the repository. Lines are numbered from 1.",
        path=("string", "Path from the root of the repository"),
        first=("integer", "First line to return; the default is 1"),
        last=("integer", "Last line to return; the default is the end of the file"),
    ),
    tool(
        "search",
        "Search all files for a regular expression. Returns matching lines with their paths and line numbers.",
        pattern=("string", "The regular expression"),
        path=("string", "Only search below this path"),
    ),
    tool("list_files", "List the files below a directory.", path=("string", "The directory")),
    tool(
        "edit_file",
        "Replace one piece of text in a file. The old text must occur exactly once.",
        path=("string", "Path from the root of the repository"),
        old=("string", "The text to replace"),
        new=("string", "The text to put in its place"),
    ),
    tool(
        "run",
        "Run a shell command in the root of the repository and return its output.",
        command=("string", "The command"),
    ),
]


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def read(path, first=1, last=None):
    lines = git("show", f"{COMMIT}:{path}").splitlines()[first - 1 : last]
    return "\n".join(f"{i:>4}  {line}" for i, line in enumerate(lines, first))


def search(pattern, path="."):
    found = git("grep", "-nE", pattern, COMMIT, "--", path)
    return found.replace(f"{COMMIT}:", "").rstrip()


def list_files(path):
    return git("ls-tree", "-r", "--name-only", COMMIT, "--", path).rstrip()


def edit(path, old, new):
    assert git("show", f"{COMMIT}:{path}").count(old) == 1, (path, old)
    return f"Replaced 1 occurrence in {path}."


REAL_TOOLS = {"read_file": read, "search": search, "list_files": list_files, "edit_file": edit}


# Each task has what the user writes, the assistant's steps, and its last message.
TASKS = json.loads((ROOT / "scripts/session_source.json").read_text())


def main():
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-0.6B")
    messages = [{"role": "system", "content": SYSTEM}]
    turns = []
    before = ""

    def render(**options):
        return tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False, **options)

    def reply(message):
        """Records one request to the model: its prompt and its reply."""
        nonlocal before
        prompt = render(add_generation_prompt=True)
        messages.append(message)
        whole = render()
        assert whole.startswith(prompt)
        text = whole[len(prompt) :].removesuffix("\n")
        kept = len(os.path.commonprefix([before, prompt]))
        # Count in bytes, as Rust does, and only store what is new.
        turns.append({"keep": len(prompt[:kept].encode()), "prompt": prompt[kept:], "reply": text})
        before = prompt + text

    for task in TASKS:
        messages.append({"role": "user", "content": task["user"]})
        for s in task["steps"]:
            name, arguments = s["tool"], s["arguments"]
            result = s.get("result") or REAL_TOOLS[name](**arguments)
            call = {"type": "function", "function": {"name": name, "arguments": arguments}}
            reply(
                {
                    "role": "assistant",
                    "reasoning_content": s["thinking"],
                    "content": s["text"],
                    "tool_calls": [call],
                }
            )
            messages.append({"role": "tool", "content": result})
        reply({"role": "assistant", "reasoning_content": task["thinking"], "content": task["answer"]})

    out = ROOT / "scripts/session.json"
    out.write_text(json.dumps({"turns": turns}, ensure_ascii=False, indent=1) + "\n")
    count = lambda text: len(tokenizer.encode(text))
    print(f"{len(turns)} turns, {count(before)} tokens at the end")
    print(f"{sum(count(t['reply']) for t in turns)} tokens of replies")


if __name__ == "__main__":
    main()
