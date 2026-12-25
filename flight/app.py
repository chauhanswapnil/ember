"""A local page to pick a model and chat with it, and the learning site in flight/site.
Works with no internet.

    flight/start.sh

Ember runs the models in models/ that it supports. Any .gguf file in models/ runs
in llama.cpp. One model is loaded at a time, to leave memory for everything else.
"""

import http.server
import json
import mimetypes
import os
import pathlib
import platform
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("PORT", 8090))
LLAMA_PORT = PORT + 1
CONTEXT = 8192
WORKER = ROOT / "target/release/examples/worker"
INSPECT = ROOT / "target/release/examples/inspect"
LOGS = ROOT / "reference/flight-logs"
# The only files that a browser can ask for.
PUBLIC = [ROOT / "flight/site", ROOT / "reference/reading"]
PUBLIC_FILES = [ROOT / "flight" / name for name in ("style.css", "learn.css", "learn.js")]
BACKEND = "metal" if platform.system() == "Darwin" else "cpu"


def models():
    """Every model that can run, by the name shown in the page."""
    found = {}
    for config in sorted((ROOT / "models").glob("*/config.json")):
        if (config.parent / "model.safetensors").exists():
            found[f"{config.parent.name} (Ember)"] = config.parent
    ggufs = sorted((ROOT / "models").rglob("*.gguf"))
    for file in ggufs + sorted((ROOT / "reference/engines").glob("*.gguf")):
        name = file.stem if file.is_relative_to(ROOT / "models") else f"Qwen3-0.6B-{file.stem}"
        if not name.startswith("mmproj"):
            found[f"{name} (llama.cpp)"] = file
    return found


def start(command, name, **options):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"{name}.txt", "w") as log:
        return subprocess.Popen([str(c) for c in command], cwd=ROOT, stderr=log, **options)


def failed(name):
    lines = (LOGS / f"{name}.txt").read_text(errors="replace").strip().splitlines()
    return RuntimeError(f"{name} stopped. " + " ".join(lines[-3:]))


class Ember:
    def __init__(self, path):
        self.process = start(
            [WORKER, BACKEND, path, CONTEXT],
            "ember",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.read()

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            self.process.wait()
            raise failed("ember")
        return json.loads(line)

    def chat(self, request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        while True:
            answer = self.read()
            yield answer
            if "text" not in answer:
                return


class Llama:
    def __init__(self, path):
        server = next((ROOT / "reference/engines").rglob("llama-server"), None)
        if server is None:
            raise RuntimeError("llama-server is not in reference/engines")
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", LLAMA_PORT)) == 0:
                raise RuntimeError(f"another program is using port {LLAMA_PORT}")
        self.process = start(
            [server, "-m", path, "-c", CONTEXT, "-np", 1, "-ngl", 99, "--offline"]
            + ["--host", "127.0.0.1", "--port", LLAMA_PORT],
            "llama",
            stdout=subprocess.DEVNULL,
        )
        while True:
            if self.process.poll() is not None:
                raise failed("llama")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health"):
                    return
            except OSError:
                time.sleep(0.3)

    def chat(self, request):
        body = {
            "messages": request["messages"],
            "temperature": request["temperature"],
            "top_k": 20,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": request["think"]},
        }
        call = urllib.request.Request(
            f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            response = urllib.request.urlopen(call)
        except urllib.error.HTTPError as error:
            raise RuntimeError(json.load(error)["error"]["message"]) from error
        with response:
            for line in response:
                data = line.decode().removeprefix("data: ").strip()
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"]["message"])
                for choice in event.get("choices", []):
                    delta = choice["delta"]
                    if delta.get("reasoning_content"):
                        yield {"thought": delta["reasoning_content"]}
                    if delta.get("content"):
                        yield {"text": delta["content"]}
                if "timings" in event:
                    t = event["timings"]
                    reused = t.get("cache_n", 0)
                    yield {
                        "stats": {
                            "reused": reused,
                            "new": t["prompt_n"],
                            "prompt_speed": t["prompt_per_second"],
                            "made": t["predicted_n"],
                            "speed": t["predicted_per_second"],
                            "context": reused + t["prompt_n"] + t["predicted_n"],
                            "capacity": CONTEXT,
                        }
                    }


class Engine:
    """The loaded model, if any."""

    def __init__(self):
        self.lock = threading.Lock()
        self.name = None
        self.running = None

    def use(self, name):
        if self.name != name or self.running.process.poll() is not None:
            self.stop()
            path = models()[name]
            self.running = (Llama if path.suffix == ".gguf" else Ember)(path)
            self.name = name
        return self.running

    def stop(self):
        """Only ever stops the process that this program started."""
        running, self.running, self.name = self.running, None, None
        if running:
            running.process.kill()
            running.process.wait()


ENGINE = Engine()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def begin(self, status, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def allowed(self):
        # Keeps other web sites from reaching this server through the browser.
        if self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return True
        self.begin(403, "text/plain")
        return False

    def do_GET(self):
        if not self.allowed():
            return
        if self.path in ("/", "/inside"):
            page = "app.html" if self.path == "/" else "inside.html"
            self.begin(200, "text/html; charset=utf-8")
            self.wfile.write((ROOT / "flight" / page).read_bytes())
        elif self.path == "/models":
            self.begin(200, "application/json")
            self.wfile.write(json.dumps(list(models())).encode())
        else:
            self.send_file()

    def send_file(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        file = (ROOT / path.lstrip("/")).resolve()
        public = file in PUBLIC_FILES or any(file.is_relative_to(folder) for folder in PUBLIC)
        if not public or not file.is_file():
            self.begin(404, "text/plain")
            self.wfile.write(b"There is no such page.")
            return
        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self.begin(200, f"{kind}; charset=utf-8" if kind.startswith("text/") else kind)
        self.wfile.write(file.read_bytes())

    def do_POST(self):
        if not self.allowed():
            return
        if (
            self.path not in ("/chat", "/inspect")
            or self.headers.get("Content-Type") != "application/json"
        ):
            self.begin(404, "text/plain")
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/inspect":
            self.inspect(request["text"])
            return
        self.begin(200, "application/x-ndjson")
        with ENGINE.lock:
            try:
                if ENGINE.name != request["model"]:
                    self.send({"status": "Loading the model"})
                for answer in ENGINE.use(request["model"]).chat(request):
                    self.send(answer)
            except ConnectionError:
                # The page went away or Stop was pressed, in the middle of a reply.
                ENGINE.stop()
            except Exception as error:
                ENGINE.stop()
                try:
                    self.send({"error": str(error)})
                except ConnectionError:
                    pass

    def inspect(self, text):
        # A small model on the CPU, so it can run beside the one that chats.
        done = subprocess.run(
            [INSPECT, ROOT / "models/Qwen3-0.6B-4bit", text], capture_output=True, check=False
        )
        self.begin(200, "application/json")
        failure = {"error": done.stderr.decode(errors="replace").strip()}
        self.wfile.write(done.stdout if done.returncode == 0 else json.dumps(failure).encode())

    def send(self, answer):
        self.wfile.write(json.dumps(answer).encode() + b"\n")
        self.wfile.flush()


def main():
    if not WORKER.exists():
        sys.exit("Build it first: cargo build --release --offline --examples")
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"Port {PORT} is in use. Is this already running? See http://127.0.0.1:{PORT}")
    server.daemon_threads = True
    # Closing the terminal window must stop the model too, not only Ctrl-C.
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.default_int_handler)
    print(f"Open http://127.0.0.1:{PORT}   (Ctrl-C here stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.stop()


if __name__ == "__main__":
    main()
