#!/usr/bin/env python3
"""Deterministic CPU grading for the expanded coding suites.

  CRUXEval-O /800  official direct-output prompt -> prediction literal extracted
                   from the [ANSWER] block; graded by executing
                   `code; assert <gold_output> == <prediction>` (CRUXEval's own
                   check_correctness recipe) in a forked, rlimited child.
  CRUXEval-I /800  official direct-input prompt -> `assert f(<args>) == <gold>`
                   executed the same way.
  BCB-hard /148    BigCodeBench-Hard v0.1.4 `test` unittest run against the
                   generated script (`code + test`), in a forked child.
                   Tasks whose declared third-party libs are not importable in
                   this environment are reported separately as env_skip and are
                   NOT counted as model failures.

Usage:
  grade_local.py --bundle DIR --arm stock=/path/to/raw_dir [--arm v2b=...]
                 [--gold]        # grade ground truth instead of generations
                 [--out DIR]
"""
import argparse
import importlib.util
import json
import os
import re
import resource
import select
import signal
import sys
import tempfile
import time

SANDBOX_AS_LIMIT = 4 << 30
DEFAULT_TIMEOUT = 8.0


def reliability_guard():
    """Cheap destructive-call guard (CRUXEval/evalplus-style), applied in-child."""
    import builtins
    for name in ("exit", "quit"):
        setattr(builtins, name, None)
    import os as _os
    for name in ("system", "remove", "removedirs", "rmdir", "rename", "renames", "replace",
                 "unlink", "chmod", "chown", "fchmod", "fchown", "setuid", "fork", "forkpty",
                 "kill", "killpg", "putenv", "truncate", "chroot", "lchflags", "lchmod"):
        if hasattr(_os, name):
            try:
                setattr(_os, name, None)
            except Exception:
                pass
    import shutil
    shutil.rmtree = None
    shutil.move = None
    import subprocess
    subprocess.Popen = None


def run_program(program, timeout=DEFAULT_TIMEOUT, cwd=None, guard="strict"):
    """Run `program` in a forked child. Returns (ok, reason).

    guard="strict"  CRUXEval recipe: destructive os/subprocess calls disabled.
    guard="light"   BigCodeBench recipe: rlimits only (their tests patch
                    subprocess/os themselves, so disabling them breaks valid tasks).
    """
    cwd = cwd or tempfile.mkdtemp(prefix="grade_")
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        try:
            os.close(r)
            os.setsid()
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
            os.dup2(devnull, 2)
            os.chdir(cwd)
            resource.setrlimit(resource.RLIMIT_AS, (SANDBOX_AS_LIMIT, SANDBOX_AS_LIMIT))
            resource.setrlimit(resource.RLIMIT_DATA, (SANDBOX_AS_LIMIT, SANDBOX_AS_LIMIT))
            resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 1, int(timeout) + 2))
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
            try:
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            except Exception:
                pass
            if guard == "strict":
                reliability_guard()
            else:
                import builtins
                builtins.exit = None
                builtins.quit = None
            g = {"__name__": "__main__", "__file__": "<candidate>"}
            exec(compile(program, "<candidate>", "exec"), g)
            os.write(w, b"PASS")
        except BaseException as exc:  # noqa: BLE001
            try:
                os.write(w, ("FAIL %s: %s" % (type(exc).__name__, str(exc)[:300])).encode())
            except Exception:
                pass
        finally:
            os._exit(0)

    os.close(w)
    buf = b""
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([r], [], [], left)
            if not ready:
                timed_out = True
                break
            chunk = os.read(r, 4096)
            if not chunk:
                break
            buf += chunk
    finally:
        os.close(r)
        try:
            if timed_out:
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            os.waitpid(pid, 0)
        except Exception:
            pass
    if timed_out:
        return False, "timeout"
    msg = buf.decode(errors="replace").strip()
    return msg.startswith("PASS"), (msg[5:] if msg.startswith("FAIL") else msg)


# ------------------------------------------------------------------ extraction --
def answer_block(content):
    if not content:
        return ""
    m = re.search(r"\[ANSWER\](.*?)(\[/ANSWER\]|$)", content, re.S)
    return (m.group(1) if m else content).strip()


def extract_output_prediction(content):
    ans = answer_block(content)
    m = re.findall(r"assert\s+f\((.*)\)\s*==\s*(.+)", ans, re.S)
    if m:
        pred = m[-1][1].strip()
    else:
        lines = [l.strip() for l in ans.splitlines() if l.strip()]
        if not lines:
            return None
        pred = lines[-1]
        pred = re.sub(r"^assert\s+f\(.*\)\s*==\s*", "", pred)
        pred = pred.lstrip("=").strip()
    pred = pred.strip().strip("`").strip()
    pred = re.sub(r"\s+#.*$", "", pred)
    return pred or None


def extract_input_args(content):
    ans = answer_block(content)
    m = re.findall(r"assert\s+f\((.*)\)\s*==\s*", ans, re.S)
    if not m:
        return None
    args = m[-1].strip()
    if args in ("??", "..."):
        return None  # unfilled placeholder
    return args  # "" is legitimate: zero-argument function


def extract_code(content, entry_point):
    if not content:
        return None
    s = content.replace("\r\n", "\n")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, re.S)
    code = max(blocks, key=len) if blocks else s
    code = re.sub(r"^\s*```\w*\s*\n", "", code)
    code = re.sub(r"\n```\s*$", "\n", code)
    out = []
    for line in code.split("\n"):
        if re.match(r"^if\s+__name__\s*==", line):
            break
        out.append(line)
    code = "\n".join(out).strip("\n")
    if f"def {entry_point}(" not in code:
        return None
    return code


def libs_available(libs):
    missing = []
    for lib in libs or []:
        name = lib.split(".")[0]
        if name in sys.stdlib_module_names:
            if name in ("cgi", "cgi_import_removed"):  # removed in Python 3.13
                if importlib.util.find_spec(name) is None:
                    missing.append(name)
            continue
        if name in ("sklearn",):
            name = "sklearn"
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(lib)
        except (ImportError, ValueError, ModuleNotFoundError):
            missing.append(lib)
    return missing


# ---------------------------------------------------------------------- grading --
def grade_cruxeval_o(row, task):
    pred = extract_output_prediction(row.get("content") or "")
    if pred is None:
        return False, "no-answer", None
    program = "%s\nassert %s == %s" % (task["code"], task["output"], pred)
    ok, why = run_program(program, timeout=8.0)
    return ok, ("pass" if ok else why), pred


def grade_cruxeval_i(row, task):
    args = extract_input_args(row.get("content") or "")
    if args is None:
        return False, "no-answer", None
    program = "%s\nassert %s == f(%s)" % (task["code"], task["output"], args)
    ok, why = run_program(program, timeout=8.0)
    return ok, ("pass" if ok else why), args


def grade_bcb(row, task):
    code = extract_code(row.get("content") or "", task["entry_point"])
    if code is None:
        return False, "no-code", None
    program = (
        "import unittest, os, sys\n"
        + code
        + "\n\n"
        + task["test"]
        + "\n\n_res = unittest.TextTestRunner(stream=open(os.devnull, 'w'), verbosity=0)"
        ".run(unittest.TestLoader().loadTestsFromTestCase(TestCases))\n"
        "assert _res.wasSuccessful(), 'test failures: %s' % (len(_res.failures) + len(_res.errors))\n"
    )
    ok, why = run_program(program, timeout=30.0, guard="light")
    return ok, ("pass" if ok else why), code[:80]


GRADERS = {"cruxeval_o": grade_cruxeval_o, "cruxeval_i": grade_cruxeval_i, "bcb_hard": grade_bcb}


def load_tasks(bundle, suite):
    return {json.loads(l)["task_id"]: json.loads(l) for l in open("%s/%s.jsonl" % (bundle, suite)) if l.strip()}


def gold_row(suite, task):
    if suite == "cruxeval_o":
        return {"task_id": task["task_id"], "content": "[ANSWER]\nassert f(%s) == %s\n[/ANSWER]"
                % (task["input"], task["output"])}
    if suite == "cruxeval_i":
        return {"task_id": task["task_id"], "content": "[ANSWER]\nassert f(%s) == %s\n[/ANSWER]"
                % (task["input"], task["output"])}
    return {"task_id": task["task_id"],
            "content": "```python\n" + task["code_prompt"] + task["canonical_solution"] + "\n```"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--suite", default="cruxeval_o,cruxeval_i,bcb_hard")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="/research/work/expanded-coding-v2/graded")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    arms = a.arm if a.arm else (["gold=/nonexistent"] if a.gold else [])
    for spec in arms:
        name, path = spec.split("=", 1)
        results = {"arm": name, "suites": {}}
        for suite in a.suite.split(","):
            tasks = load_tasks(a.bundle, suite)
            rows = []
            if a.gold:
                rows = [gold_row(suite, t) for t in tasks.values()]
            else:
                raw = os.path.join(path, "%s_raw.jsonl" % suite)
                if not os.path.exists(raw):
                    print("MISSING %s" % raw)
                    continue
                rows = [json.loads(l) for l in open(raw) if l.strip()]
            if a.limit:
                rows = rows[:a.limit]

            graded, env_skips, counts = [], [], {"pass": 0, "fail": 0, "env_skip": 0}
            t0 = time.time()
            for i, row in enumerate(rows):
                task = tasks.get(row["task_id"])
                if task is None:
                    graded.append({"task_id": row["task_id"], "passed": False, "reason": "unknown-task"})
                    counts["fail"] += 1
                    continue
                if suite == "bcb_hard":
                    missing = libs_available(task["libs"])
                    if missing:
                        env_skips.append({"task_id": row["task_id"], "missing_libs": missing})
                        counts["env_skip"] += 1
                        graded.append({"task_id": row["task_id"], "passed": None,
                                       "reason": "env-skip: " + ",".join(missing)})
                        continue
                ok, why, parsed = GRADERS[suite](row, task)
                counts["pass" if ok else "fail"] += 1
                graded.append({"task_id": row["task_id"], "passed": bool(ok), "reason": why,
                               "parsed": (parsed if isinstance(parsed, str) else None),
                               "finish_reason": row.get("finish_reason"),
                               "completion_tokens": row.get("completion_tokens"),
                               "reasoning_tokens": row.get("reasoning_tokens")})
                if (i + 1) % 200 == 0:
                    print("  %s/%s %d/%d pass=%d" % (name, suite, i + 1, len(rows), counts["pass"]), flush=True)

            n_scored = counts["pass"] + counts["fail"]
            summary = {"suite": suite, "arm": name, "tasks": len(rows), "scored": n_scored,
                       "passed": counts["pass"], "failed": counts["fail"],
                       "env_skipped": counts["env_skip"],
                       "pass_rate_scored": round(100.0 * counts["pass"] / max(n_scored, 1), 2),
                       "elapsed_secs": round(time.time() - t0, 1)}
            results["suites"][suite] = summary
            out_path = os.path.join(a.out, "%s_%s.json" % (name, suite))
            with open(out_path, "w") as f:
                f.write(json.dumps({"summary": summary, "rows": graded, "env_skips": env_skips}, indent=1) + "\n")
            print("SUMMARY " + json.dumps(summary), flush=True)
        with open(os.path.join(a.out, "%s_summary.json" % name), "w") as f:
            f.write(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
