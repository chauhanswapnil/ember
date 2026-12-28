"""Replays the session that make.py wrote in Ember, or in a server that speaks the
OpenAI protocol (llama-server, oMLX), and writes one JSON line per turn.

    run.py ember  SESSION OUT --command "target/release/examples/agent_session MODEL metal 16 40960"
    run.py server SESSION OUT --url http://127.0.0.1:18081 --model NAME

For every turn it measures how long the engine takes from getting the prompt to its first
token. With --ready it first sends the part of the prompt that is known before the user or
the tool answers, and times that apart. Then the recorded reply is put in the cache, which
is not timed. No engine is made to wait: report.py works out what the user would notice.

With --questions it asks the questions instead and keeps what the model writes.

Uses only the standard library.
"""

import argparse
import json
import re
import shlex
import subprocess
import time
import urllib.request


class Ember:
    def __init__(self, command):
        self.process = subprocess.Popen(
            shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.pid = self.process.pid

    def step(self, **step):
        self.process.stdin.write(json.dumps(step) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit("Ember stopped")
        return json.loads(line)

    def turn(self, turn):
        return self.step(read=turn["prompt"])

    def read(self, text):
        return self.step(read=text)

    def append(self, turn):
        self.step(append=turn["reply"])

    def ask(self, prompt, limit):
        return self.step(read=prompt, write=limit)


class Server:
    def __init__(self, url, model, key, tools):
        self.url, self.model, self.key, self.tools = url, model, key, tools

    def post(self, path, body):
        """Sends a request and times the first piece of output."""
        body = {"model": self.model, "stream": True, "temperature": 0, "cache_prompt": True,
                "stream_options": {"include_usage": True}, **body}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        request = urllib.request.Request(self.url + path, json.dumps(body).encode(), headers)
        start = time.perf_counter()
        first, last, text, usage, timings = None, None, "", {}, {}
        with urllib.request.urlopen(request, timeout=1800) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                data = json.loads(line[6:])
                if "error" in data:
                    raise SystemExit(data)
                usage = data.get("usage") or usage
                timings = data.get("timings") or timings
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = choice.get("text") or delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if piece:
                        last = time.perf_counter()
                        first = first or last
                    text += piece
        end = time.perf_counter()
        details = usage.get("prompt_tokens_details") or {}
        return {
            "tokens": usage.get("prompt_tokens"),
            "reused": details.get("cached_tokens", timings.get("cache_n")),
            "seconds": (first or end) - start,
            "text": text,
            "written": usage.get("completion_tokens"),
            "write_seconds": (last or end) - (first or end),
            "server_ms": timings.get("prompt_ms"),
        }

    def turn(self, turn):
        # As a chat, so that the server knows where each message starts.
        return self.post("/v1/chat/completions", {
            "messages": turn["messages"], "tools": self.tools, "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": True}})

    def read(self, text):
        return self.post("/v1/completions", {"prompt": text, "max_tokens": 1})

    def append(self, turn):
        self.read(turn["prompt"] + turn["reply"])

    def ask(self, prompt, limit):
        return self.post("/v1/completions", {"prompt": prompt, "max_tokens": limit, "stop": ["<|im_end|>"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["ember", "server"])
    parser.add_argument("session")
    parser.add_argument("out")
    parser.add_argument("--command")
    parser.add_argument("--url")
    parser.add_argument("--model", default="model")
    parser.add_argument("--key", default="none")
    parser.add_argument("--ready", action="store_true")
    parser.add_argument("--questions", choices=["prompt", "full_prompt"])
    parser.add_argument("--turns", type=int)
    options = parser.parse_args()
    session = json.load(open(options.session))
    if options.engine == "ember":
        engine = Ember(options.command)
    else:
        engine = Server(options.url, options.model, options.key, session["tools"])
    with open(options.out, "w") as out:
        def write(record):
            out.write(json.dumps(record) + "\n")
            out.flush()

        if options.questions:
            for q in session["questions"][: options.turns]:
                result = engine.ask(q[options.questions], 200)
                text = result["text"]
                right = bool(re.search(q["answer"], text.split("<tool_call>")[0]))
                looks = "<tool_call>" in text
                write({**{k: q[k] for k in ("ask", "answer", "in_view", "after")}, **result, "right": right, "looks_again": looks})
                print("right" if right else "looks" if looks else "WRONG", q["ask"], "->", text[:150].replace("\n", " "), flush=True)
            return
        for i, turn in enumerate(session["turns"][: options.turns], 1):
            ready = engine.read(turn["ready"]) if options.ready and turn["ready"] else None
            result = engine.turn(turn)
            engine.append(turn)
            result.pop("text", None)
            write({"turn": i, "gap": turn["gap"], "ready": ready and {k: ready[k] for k in ("tokens", "reused", "seconds")}, **result})
            print(i, turn["gap"], result["tokens"], result["reused"], f"{result['seconds']:.2f}s", ready and f"ready {ready['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
