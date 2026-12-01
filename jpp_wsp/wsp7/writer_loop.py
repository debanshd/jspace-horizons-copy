"""Experiment 7 (RULE7.md): a copy of wsp6/writer_loop.py with the volume path, the J-lens prompt and a $30 stop.

Experiment 6's writer loop, run from this session: the writer model is called through OpenRouter (the key is added by
the session's proxy), its ```python blocks run in the pod's Jupyter kernel and its ```forward blocks go to the pod's forward-pass
server. dspy-wsp's loop and prompt (dspy_wsp/optimizer.py, prompts.py, MIT), around a lens instead of a served model.

    python jpp_wsp/wsp7/writer_loop.py --state <CPU pod state json> --out jpp_wsp/out7
"""

import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pod import CA, PROXY, Jupyter  # noqa: E402

WRITER = "openai/gpt-6-astra"
EFFORT = "max"
MAX_PASSES, MAX_CODE_RUNS, MAX_TURNS = 25, 80, 120
COST_STOP = 30.0  # RULE7.md: the key has about $37 left
TIMEOUT, MAX_OUTPUT = 900, 6000
ROOT = "workspace/wsp7"  # on the pod, relative to Jupyter's root
BLOCK = re.compile(r"```(python|forward)[^\n]*\n(.*?)```", re.S)

# the task prompt, adapted from dspy-wsp's decision-model prompt; {fields} are filled at run time
TASK = (Path(__file__).parent / "task_prompt7.txt").read_text().strip()


class Kernel:
    """the writer's Jupyter kernel on the pod, run over the Jupyter websocket"""

    def __init__(self, jp: Jupyter, setup_code: str):
        self.jp, self.setup_code, self.kid = jp, setup_code, None

    def start(self) -> str:
        r = requests.post(f"{self.jp.base}/api/kernels", headers=self.jp.h, json={"name": "python3"}, timeout=60)
        r.raise_for_status()
        self.kid = r.json()["id"]
        return self.run(self.setup_code, timeout=600)

    def run(self, code: str, timeout: int = TIMEOUT) -> str:
        import websocket

        ws = websocket.create_connection(
            f"wss://{self.jp.base.removeprefix('https://')}/api/kernels/{self.kid}/channels",
            header=[f"Authorization: {self.jp.h['Authorization']}"],
            http_proxy_host=PROXY[0], http_proxy_port=PROXY[1], proxy_type="http", sslopt={"ca_certs": CA}, timeout=30,
        )  # fmt: skip
        mid = uuid.uuid4().hex
        msg = {
            "header": {"msg_id": mid, "username": "writer", "session": uuid.uuid4().hex, "msg_type": "execute_request", "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
            "content": {"code": code, "silent": False, "store_history": True, "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
        }  # fmt: skip
        ws.send(json.dumps(msg))
        out, t0 = [], time.time()
        while True:
            if time.time() - t0 > timeout:
                requests.post(f"{self.jp.base}/api/kernels/{self.kid}/interrupt", headers=self.jp.h, timeout=60)
                out.append(f"\n[interrupted: the run exceeded {timeout} s]")
                break
            try:
                m = json.loads(ws.recv())
            except websocket.WebSocketTimeoutException:
                continue
            if m.get("parent_header", {}).get("msg_id") != mid:
                continue
            t, c = m["msg_type"], m["content"]
            if t == "stream":
                out.append(c["text"])
            elif t in ("execute_result", "display_data"):
                out.append(c["data"].get("text/plain", "") + "\n")
            elif t == "error":
                tb = re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(c["traceback"]))
                out.append(tb[-3000:] + "\n")
            elif t == "status" and c["execution_state"] == "idle":
                break
        ws.close()
        text = "".join(out)
        return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + f"\n[output cut at {MAX_OUTPUT} characters]"

    def alive(self) -> bool:
        r = requests.get(f"{self.jp.base}/api/kernels/{self.kid}", headers=self.jp.h, timeout=60)
        return r.status_code == 200 and r.json().get("execution_state") != "dead"


def writer_call(messages: list[dict]) -> tuple[str, float, dict]:
    body = {"model": WRITER, "messages": messages, "reasoning": {"effort": EFFORT}, "usage": {"include": True}, "max_tokens": 64000}
    for attempt in range(5):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer proxy-injected"},
                              json=body, timeout=1800)  # fmt: skip
            d = r.json()
            if "error" in d:
                raise RuntimeError(str(d["error"])[:300])
            u = d.get("usage", {})
            return d["choices"][0]["message"]["content"] or "", float(u.get("cost") or 0), u
        except Exception as e:  # noqa: BLE001
            print(f"writer call failed ({attempt + 1}/5): {e}", flush=True)
            time.sleep(30 * (attempt + 1))
    raise SystemExit("the writer could not be reached")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jp = Jupyter(json.loads(args.state.read_text()))
    split = json.loads(jp.read(f"{ROOT}/split.json"))
    kernel = Kernel(jp, (Path(__file__).parent / "kernel_setup.py").read_text())
    print("kernel:", kernel.start().strip(), flush=True)

    prompt = TASK.format(timeout=TIMEOUT, max_output=f"{MAX_OUTPUT:,}", max_code_runs=MAX_CODE_RUNS, max_passes=MAX_PASSES,
                         n_practice=len(split["practice"]), n_validation=len(split["validation"]))  # fmt: skip
    messages = [{"role": "user", "content": prompt}]
    passes = code_runs = req_no = 0
    cost = 0.0
    final_asked = False
    log = open(args.out / "transcript.jsonl", "a")

    def record(role, content, **extra):
        log.write(json.dumps({"t": time.time(), "role": role, "content": content} | extra) + "\n")
        log.flush()

    record("user", prompt)
    for turn in range(1, MAX_TURNS + 1):
        reply, c, usage = writer_call(messages)
        cost += c
        messages.append({"role": "assistant", "content": reply})
        record("assistant", reply, cost=c, usage=usage)
        m = BLOCK.search(reply)
        status = f"[forward passes used: {passes} of {MAX_PASSES}; Python runs used: {code_runs} of {MAX_CODE_RUNS}]"
        print(f"turn {turn}: {m.group(1) if m else 'no block'}; cost so far ${cost:.2f}; {status}", flush=True)
        if cost >= COST_STOP and not final_asked:
            result = ("The session's writer budget is spent. Make your final choice now: the tensors in /workspace/wsp7/work/edited are "
                      "submitted as they are. Reply without a code block with your summary.")  # fmt: skip
            final_asked = True
        elif m is None:
            if passes >= MAX_PASSES or final_asked:
                print("the writer finished", flush=True)
                break
            result = f"No code block found. The session continues until all forward passes are used. {status}"
        elif m.group(1) == "python":
            if code_runs >= MAX_CODE_RUNS:
                result = f"No Python runs left. {status}"
            else:
                code_runs += 1
                result = kernel.run(m.group(2))
                if not kernel.alive():
                    kernel.start()
                    result += "\n[the kernel was restarted: its variables are lost; the defined API is back]"
        else:  # forward
            if passes >= MAX_PASSES:
                result = f"No forward passes left. {status}"
            else:
                try:
                    req = json.loads(m.group(2))
                    req_no += 1
                    jp.put_file(f"{ROOT}/queue/req_{req_no}.json", json.dumps(req).encode())
                    t0 = time.time()
                    while (resp := jp.read(f"{ROOT}/queue/resp_{req_no}.json")) is None and time.time() - t0 < TIMEOUT:
                        time.sleep(3)
                    if resp is None:
                        result = "The forward pass timed out; it did not count."
                    else:
                        r = json.loads(resp)
                        passes += int(r["counted"])
                        result = r["text"]
                except json.JSONDecodeError as e:
                    result = f"The forward block is not valid JSON ({e}); it did not count."
        status = f"[forward passes used: {passes} of {MAX_PASSES}; Python runs used: {code_runs} of {MAX_CODE_RUNS}]"
        if passes >= MAX_PASSES and not final_asked:
            result += ("\nAll forward passes are used. Make your final choice: leave in /workspace/wsp7/work/edited the edit with the best "
                       "paired gain confirmed on the validation set, or no edit; then reply without a code block with your summary.")  # fmt: skip
            final_asked = True
        content = f"{result}\n{status}"
        messages.append({"role": "user", "content": content})
        record("user", content)
    (args.out / "writer_run.json").write_text(json.dumps({"writer": WRITER, "effort": EFFORT, "turns": turn, "passes": passes,
                                                         "code_runs": code_runs, "cost_usd": round(cost, 2)}, indent=1))  # fmt: skip
    print(f"done: {turn} turns, {passes} passes, {code_runs} Python runs, ${cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
