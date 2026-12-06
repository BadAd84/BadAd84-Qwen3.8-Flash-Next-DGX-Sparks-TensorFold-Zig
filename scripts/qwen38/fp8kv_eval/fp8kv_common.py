"""Shared prompts, long-item generator and scorers for docs/FP8-KV-QUALITY-EVAL.md (OTS-561)."""
import ast, gzip, hashlib, json, os, random, re, subprocess, sys
from decimal import Decimal, InvalidOperation

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")
sys.path.insert(0, VENDOR)

SEED = 561
MAX_TOKENS = {"math": 768, "code": 768, "chat": 1024, "long": 32}
REPLY_INSTR = ("Reply with one ```python block containing the complete function (signature and body) "
               "and nothing else.")
MATH_INSTR = "Solve the problem step by step. End with a final line: Answer: <number>"
# Qwen3 non-thinking chat template, used only to size long prompts (the server applies the real one)
TEMPLATE_PRE = "<|im_start|>user\n"
TEMPLATE_POST = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------- sources ----------------
def gsm8k():
    return jl(os.path.join(VENDOR, "gsm8k_test.jsonl"))


def humaneval():
    return sorted(jl(os.path.join(VENDOR, "HumanEval.jsonl.gz")), key=lambda r: int(r["task_id"].split("/")[1]))


def mbpp():
    d = json.load(open(os.path.join(VENDOR, "sanitized-mbpp.json")))
    return sorted((r for r in d if r["task_id"] > 10), key=lambda r: r["task_id"])  # 1-10 = few-shot prompt split


def ifeval():
    return jl(os.path.join(VENDOR, "instruction_following_eval", "input_data.jsonl"))


# ---------------- prompts ----------------
def math_messages(q):
    return [{"role": "user", "content": f"{q}\n\n{MATH_INSTR}"}]


def he_messages(prompt):
    return [{"role": "user", "content":
             f"Complete the following Python function. {REPLY_INSTR}\n\n```python\n{prompt}```"}]


def mbpp_name(rec):
    """Last top-level def of the gold code that appears in test_list[0]."""
    names = [n.name for n in ast.parse(rec["code"]).body if isinstance(n, ast.FunctionDef)]
    hit = [n for n in names if re.search(r"\b%s\b" % re.escape(n), rec["test_list"][0])]
    if not hit:
        raise ValueError(f"no function of task {rec['task_id']} appears in its first test")
    return hit[-1]


def mbpp_messages(rec, name):
    return [{"role": "user", "content":
             f"{rec['prompt']}\nYour code must define the function `{name}` and pass this test:\n"
             f"{rec['test_list'][0]}\n{REPLY_INSTR}"}]


def chat_messages(p):
    return [{"role": "user", "content": p}]


# ---------------- long retrieval ----------------
def long_lines(item_seed, n_lines, needle_pos):
    rng = random.Random(item_seed)
    lines = []
    for k in range(n_lines):
        lines.append(f"record-{rng.getrandbits(40):010x}: {rng.getrandbits(32):08x}")
    key, val = lines[needle_pos].split(": ")
    return lines, key, val


def long_messages(item_seed, n_lines, needle_pos):
    lines, key, val = long_lines(item_seed, n_lines, needle_pos)
    body = "\n".join(lines)
    q = (f"Below is a long list of records, one per line, as `key: value`.\n\n{body}\n\n"
         f"What is the value for the key {key}? Reply with only the value.")
    return [{"role": "user", "content": q}], val


def messages_sha(messages):
    return sha256_bytes(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode())


# ---------------- scoring ----------------
_NUM = r"-?\$?\s*[\d,]*\.?\d+"


def _dec(s):
    s = s.replace("$", "").replace(",", "").replace("%", "").strip().rstrip(".")
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def score_math(reply, gold):
    m = re.findall(r"Answer:\s*(" + _NUM + ")", reply)
    if m:
        got = _dec(m[-1])
    else:
        n = re.findall(r"-?\$?\d[\d,]*\.?\d*|-?\$?\.\d+", reply)
        got = _dec(n[-1]) if n else None
    return int(got is not None and got == _dec(gold))


def score_long(reply, gold):
    return int(reply.strip() == gold)


def extract_block(reply):
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S)
    return m.group(1) if m else reply


def assemble_he(rec, reply):
    """rec: HumanEval record (prompt, entry_point, test). Same function for gold and model replies."""
    block = extract_block(reply)
    ep = rec["entry_point"]
    if re.search(r"^def\s+%s\b" % re.escape(ep), block, re.M):
        head = rec["prompt"].split(f"def {ep}")[0]
        prog = head + "\n" + block
    else:
        prog = rec["prompt"] + block
    return prog + "\n\n" + rec["test"] + f"\n\ncheck({ep})\n"


def assemble_mbpp(rec, reply):
    block = extract_block(reply)
    return "\n".join(rec["test_imports"]) + "\n" + block + "\n\n" + "\n".join(rec["test_list"]) + "\n"


_SANDBOX_FLAGS = ["--rm", "-i", "--network", "none", "--read-only", "--memory", "2g", "--pids-limit", "256",
                  "--tmpfs", "/tmp:rw,size=64m", "--cap-drop", "ALL", "--user", "65534"]


def run_sandboxed(program, image, timeout=10):
    """Run model-written code in a throwaway container. Never on the bare host."""
    if not re.search(r"@sha256:[0-9a-f]{64}$", image):
        raise SystemExit("sandbox image must be pinned by digest (name@sha256:...)")
    # The time limit is enforced inside the container: killing only the docker client on a host-side
    # timeout leaves the container running (seen on forge, OTS-561). The host timeout is a backstop
    # for a hung daemon, and then the named container is killed explicitly.
    name = f"fp8kv-sbx-{os.getpid()}-{random.SystemRandom().getrandbits(48):012x}"
    cmd = ["docker", "run", "--name", name, *_SANDBOX_FLAGS, image,
           "timeout", "-s", "KILL", str(timeout), "python", "-I", "-"]
    try:
        r = subprocess.run(cmd, input=program, text=True, capture_output=True, timeout=timeout + 20)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        return 0
    return int(r.returncode == 0)


def score_chat(prompt, kwargs_row, reply):
    from instruction_following_eval import evaluation_lib as E
    inp = E.InputExample(key=0, instruction_id_list=kwargs_row["instruction_id_list"],
                         prompt=prompt, kwargs=kwargs_row["kwargs"])
    return int(E.test_instruction_following_strict(inp, {prompt: reply}).follow_all_instructions)
