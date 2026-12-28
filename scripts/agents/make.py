"""Writes the long agent session that run.py replays: scripts/agents/session.json.

Ten tasks by the same coding assistant: the five of scripts/session_source.json, then
the five in more_tasks.json. The words are scripted. What the tools return is real.

The chat has a limit, as it has on a machine with little memory. When a reply ends and
the chat is over it, tool output is replaced by a note, the oldest first, until the chat
is down to half. The latest output always stays. Agent programs commonly do this. It changes the text far back, so an engine has to read
nearly everything after it again: the wait this test is about.

With --plan pauses, output is also removed as soon as the chat is over half of the limit
when the assistant has finished and the user has to write. Then nobody is waiting yet.

Every prompt also has a part that is known before the user or the tool answers: "ready".
An engine that reads it in between hides that wait.

Needs transformers, and the tokeniser and template of a Qwen3.5 model.
"""

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_session  # noqa: E402

LIMIT = 24_000  # tokens
NOTE = "[Old output removed to save space. Run the tool again if you need it.]"
NEXT = "@@next@@"
NEW_COMMIT = "716766d"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", default=str(HERE / "session.json"))
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument("--plan", choices=["overflow", "pauses"], default="overflow")
    options = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(options.tokenizer)
    count = lambda text: len(tokenizer.encode(text))

    def render(messages, **more):
        return tokenizer.apply_chat_template(
            messages, tools=make_session.TOOLS, tokenize=False, enable_thinking=True, **more
        )

    def ready_part(messages, role):
        """What the next prompt starts with, whatever the user or tool will say."""
        text = render(messages + [{"role": role, "content": NEXT}])
        # Stop at a special token, so that what follows cannot change the last token.
        return text[: text.index(NEXT)].rsplit("<|im_start|>", 1)[0] + "<|im_start|>user"

    old = json.loads((HERE.parent / "session_source.json").read_text())
    new = json.loads((HERE / "more_tasks.json").read_text())
    questions = json.loads((HERE / "questions.json").read_text())
    messages = [{"role": "system", "content": make_session.SYSTEM}]
    full = list(messages)  # the same without anything removed
    turns, asked, trims = [], [], 0
    ready = None
    gap = None

    def add(message):
        messages.append(message)
        full.append(dict(message))

    def reply(message, tool):
        """One request to the model. `tool` says what comes before the next one."""
        nonlocal ready, gap, trims
        prompt = render(messages, add_generation_prompt=True)
        if ready is not None:
            assert prompt.startswith(ready), (prompt[len(ready) - 80 : len(ready)], ready[-80:])
        sent = [dict(m) for m in messages]
        add(message)
        whole = render(messages + [{"role": "tool" if tool else "user", "content": NEXT}])
        # The reply as the model writes it, thoughts included.
        body = f"{message['reasoning_content']}\n</think>\n\n{message['content']}"
        if tool:
            call = message["tool_calls"][0]["function"]
            body += f"\n\n<tool_call>\n<function={call['name']}>\n"
            body += "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in call["arguments"].items())
            body += "</function>\n</tool_call>"
        body += "<|im_end|>"
        if tool:
            assert whole.startswith(prompt + body), (whole[len(prompt) : len(prompt) + 200], body[:200])
        turn = {"messages": sent, "prompt": prompt, "reply": body, "ready": ready, "gap": gap}
        turns.append(turn)
        turn["trimmed"] = False
        size = count(prompt + body)
        early = options.plan == "pauses" and not tool and size > options.limit // 2
        if size > options.limit or early:
            outputs = [m for m in messages if m["role"] == "tool"]
            for m in outputs[:-1]:
                if count(render(messages + [{"role": "user", "content": NEXT}])) <= options.limit // (4 if early else 2):
                    break
                m["content"] = NOTE
            trims += 1
            turn["trimmed"] = True  # after this turn
        turn["tokens"] = size
        ready = ready_part(messages, "tool" if tool else "user")
        gap = tool or "user"

    for number, task in enumerate(old + new):
        make_session.COMMIT = "76d618b" if number < len(old) else NEW_COMMIT
        add({"role": "user", "content": task["user"]})
        for s in task["steps"]:
            name, arguments = s["tool"], s["arguments"]
            result = s.get("result") or make_session.REAL_TOOLS[name](**arguments)
            call = {"type": "function", "function": {"name": name, "arguments": arguments}}
            reply(
                {
                    "role": "assistant",
                    "reasoning_content": s["thinking"],
                    "content": s["text"],
                    "tool_calls": [call],
                },
                name,
            )
            add({"role": "tool", "content": result})
        reply(
            {"role": "assistant", "reasoning_content": task["thinking"], "content": task["answer"]},
            None,
        )
        for q in questions:
            if q["after"] != number:
                continue
            ask = {"role": "user", "content": q["ask"] + " Answer in one or two sentences. If you no longer have the information, call the tool that gets it."}
            def text(chat):
                return tokenizer.apply_chat_template(
                    chat + [ask], tools=make_session.TOOLS, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False,
                )
            short, long = text(messages), text(full)
            assert q["source"] in long, q
            asked.append({**q, "after_turn": len(turns), "prompt": short, "full_prompt": long,
                          "in_view": q["source"] in short})

    assert all(t["prompt"].startswith(t["ready"] or "") for t in turns)
    Path(options.out).write_text(json.dumps({"tools": make_session.TOOLS, "turns": turns, "questions": asked}, ensure_ascii=False))
    print(f"{len(turns)} turns, {trims} trims, limit {options.limit}, longest {max(t['tokens'] for t in turns)}")
    print("without trimming the chat ends at", count(render(full)), "tokens")
    print("sizes", [f"{t['tokens']}{'*' if t['trimmed'] else ''}" for t in turns])
    print(f"{len(asked)} questions, {sum(q['in_view'] for q in asked)} with the answer still in view")


if __name__ == "__main__":
    main()
