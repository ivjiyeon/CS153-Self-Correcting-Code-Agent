"""Test executor. Generated code NEVER runs inside the main process: each run happens in a
separate Python process with a per-test time limit, a memory limit, a scratch directory and
file-deleting / process-spawning functions disabled. Outputs are compared with the reference
outputs using EvalPlus's MBPP+ rules (exact match, float tolerance, set comparison for a few
problems). Ported from the team notebook (experiments4.ipynb), without the LiveCodeBench parts.

run_tests(...) returns a REPORT dict:
  status   'pass' | 'fail' | 'syntax_error' | 'load_error' | 'missing_function' | 'crashed'
  n_pass, n_total, all_pass, counts (status per test), error
  tests    (detail=True only) per-test status, call text, expected, actual, error + traceback
"""
import os
import pickle
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import ExperimentConfig

# Script run in the child process. Modes: "check" (score a candidate) and "trusted"
# (run the reference solution to get expected outputs and times).
WORKER_SRC = r"""
import sys, io, time, copy, signal, pickle, reprlib, resource, traceback, contextlib

SET_EQ_TASKS = {"similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly",
                "larg_nnum", "intersection_array", "find_dissimilar", "Diff"}   # from EvalPlus

class _Timeout(BaseException):
    pass

def _on_alarm(signum, frame):
    raise _Timeout()

_R = reprlib.Repr()
_R.maxlevel, _R.maxlist, _R.maxtuple, _R.maxset, _R.maxdict = 4, 15, 15, 15, 10
_R.maxstring, _R.maxlong, _R.maxother = 120, 60, 120

def short_repr(value):
    try:
        return _R.repr(value)
    except BaseException:
        return "<unprintable>"

def call_repr(entry_point, arguments):
    text = entry_point + "(" + ", ".join(short_repr(a) for a in arguments) + ")"
    return text if len(text) <= 300 else text[:297] + "..."

def fmt_exc(error, code):
    lines = code.splitlines()
    trace = []
    for frame in traceback.extract_tb(error.__traceback__):
        if frame.filename == "solution.py":
            source = lines[frame.lineno - 1].strip() if 0 < (frame.lineno or 0) <= len(lines) else ""
            trace.append(f"line {frame.lineno}, in {frame.name}: {source}")
    return {"type": type(error).__name__, "message": str(error)[:300], "traceback": trace[-6:]}

def is_floats(value):
    if isinstance(value, float):
        return True
    if isinstance(value, (list, tuple)) and value:
        return all(isinstance(item, float) for item in value)
    return False

def outputs_match(output, expected, entry_point, atol):
    # EvalPlus MBPP+ comparison rules
    try:
        exact = bool(output == expected)
    except BaseException:
        exact = False
    if entry_point in SET_EQ_TASKS:
        try:
            exact = set(output) == set(expected)
        except BaseException:
            exact = False
    if atol == 0 and is_floats(expected):
        atol = 1e-6
    if not exact and atol != 0:
        try:
            import numpy as np
            if type(output) != type(expected):
                return False
            if isinstance(expected, (list, tuple)) and len(output) != len(expected):
                return False
            return bool(np.allclose(output, expected, rtol=1e-07, atol=atol))
        except BaseException:
            return False
    return exact

def _blocked(name):
    def blocked_function(*args, **kwargs):
        raise PermissionError(f"{name}() is disabled while tests run.")
    return blocked_function

def disable_destructive_functions():
    import os, shutil, subprocess
    for module, names in [
        (os, ["system", "kill", "killpg", "remove", "unlink", "rmdir", "removedirs", "rename",
              "renames", "replace", "truncate", "fork", "forkpty", "putenv", "chmod", "chown"]),
        (shutil, ["rmtree", "move", "chown"]),
        (subprocess, ["Popen", "run", "call", "check_output", "check_call"]),
    ]:
        for name in names:
            if hasattr(module, name):
                setattr(module, name, _blocked(name))

def load_function(job, sink):
    code = job["code"]
    try:
        compiled = compile(code, "solution.py", "exec")
    except SyntaxError as error:
        return None, {"status": "syntax_error",
                      "error": {"type": "SyntaxError", "message": str(error.msg),
                                "line": error.lineno, "text": (error.text or "").strip()}}
    namespace = {"__name__": "__solution__"}
    try:
        signal.setitimer(signal.ITIMER_REAL, job["load_time_limit"])
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                exec(compiled, namespace)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except _Timeout:
        return None, {"status": "load_error",
                      "error": {"type": "Timeout", "message": "Defining the code took too long.", "traceback": []}}
    except BaseException as error:
        return None, {"status": "load_error", "error": fmt_exc(error, code)}
    function = namespace.get(job["entry_point"])
    if not callable(function):
        return None, {"status": "missing_function",
                      "error": {"type": "NameError",
                                "message": f"No function named '{job['entry_point']}' was defined.",
                                "traceback": []}}
    return function, None

def run_check(job):
    sink = io.StringIO()
    function, load_problem = load_function(job, sink)
    if load_problem:
        return load_problem
    deadline = time.monotonic() + job["budget"]
    timeout_count, tests = 0, []
    for index, (arguments, expected, limit) in enumerate(zip(job["inputs"], job["expected"], job["time_limits"])):
        record = {"i": index}
        if job["detail"]:
            record["input"] = call_repr(job["entry_point"], arguments)
            record["expected"] = short_repr(expected)
        if time.monotonic() > deadline or timeout_count >= job["max_timeouts"]:
            record["status"] = "skipped"
            tests.append(record)
            continue
        try:
            signal.setitimer(signal.ITIMER_REAL, limit)
            try:
                with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    output = function(*copy.deepcopy(arguments))
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            record["status"] = "pass" if outputs_match(output, expected, job["entry_point"], job["atol"]) else "wrong"
            if job["detail"]:
                record["actual"] = short_repr(output)
        except _Timeout:
            record["status"] = "timeout"
            timeout_count += 1
        except BaseException as error:
            record["status"] = "error"
            if job["detail"]:
                record["error"] = fmt_exc(error, job["code"])
        sink.seek(0); sink.truncate()
        tests.append(record)
    return {"status": "ran", "tests": tests}

def run_trusted(job):
    # Reference solution: expected outputs + reference times. Inputs that fail are marked not ok.
    sink = io.StringIO()
    function, load_problem = load_function(job, sink)
    if load_problem:
        return load_problem
    outputs, times, ok_flags = [], [], []
    for arguments in job["inputs"]:
        arguments = copy.deepcopy(arguments)
        start = time.perf_counter()
        try:
            signal.setitimer(signal.ITIMER_REAL, job["per_case_timeout"])
            try:
                with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    output = function(*arguments)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if len(pickle.dumps(output)) > job["max_output_bytes"]:
                raise ValueError("reference output too large to store")
            outputs.append(output); ok_flags.append(True)
        except BaseException:
            outputs.append(None); ok_flags.append(False)
        times.append(time.perf_counter() - start)
    return {"status": "ran", "outputs": outputs, "times": times, "ok": ok_flags}

def main():
    with open(sys.argv[1], "rb") as job_file:
        job = pickle.load(job_file)
    out_file = open(sys.argv[2], "wb")
    memory = int(job["memory_limit_gb"] * 1024 ** 3)
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024 ** 2, 256 * 1024 ** 2))
    signal.signal(signal.SIGALRM, _on_alarm)
    disable_destructive_functions()
    try:
        result = run_trusted(job) if job["mode"] == "trusted" else run_check(job)
    except BaseException as error:
        result = {"status": "crashed", "error": {"type": type(error).__name__, "message": str(error)[:300], "traceback": []}}
    pickle.dump(result, out_file)
    out_file.close()

if __name__ == "__main__":
    main()
"""

# One thread per numeric library in test processes (numpy can fail to start under the memory
# limit on many-core nodes otherwise); fixed hash seed makes set/dict order reproducible.
WORKER_ENVIRONMENT = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                      "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
_worker_directory: Optional[str] = None


def get_worker_path() -> Path:
    """Write the worker script once per process to a private temp directory.

    Input:  none. Output: Path of the worker script.
    """
    global _worker_directory
    if _worker_directory is None:
        _worker_directory = tempfile.mkdtemp(prefix="exec_worker_")
    worker_path = Path(_worker_directory) / "exec_worker.py"
    if not worker_path.exists():
        worker_path.write_text(WORKER_SRC)
    return worker_path


def run_job(job: dict, hard_timeout_seconds: float) -> Optional[dict]:
    """Run one job in a child process.

    Input:  job (dict) - see WORKER_SRC, hard_timeout_seconds (float) - kill the child after this.
    Output: the worker's result dict, or None if the child was killed or produced no result.
    """
    worker_path = get_worker_path()
    with tempfile.TemporaryDirectory() as scratch_directory:
        job_file = Path(scratch_directory) / "job.pkl"
        output_file = Path(scratch_directory) / "out.pkl"
        with open(job_file, "wb") as job_handle:
            pickle.dump(job, job_handle)
        try:
            subprocess.run([sys.executable, str(worker_path), str(job_file), str(output_file)],
                           cwd=scratch_directory, timeout=hard_timeout_seconds, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, env=WORKER_ENVIRONMENT)
        except subprocess.TimeoutExpired:
            return None
        if output_file.exists() and output_file.stat().st_size > 0:
            try:
                with open(output_file, "rb") as output_handle:
                    return pickle.load(output_handle)
            except Exception:
                return None
    return None


def run_tests(code: str, entry_point: str, suite, absolute_tolerance: float, detail: bool,
              config: ExperimentConfig) -> Dict[str, Any]:
    """Run candidate code on a test suite and build a report.

    Input:  code (str), entry_point (str), suite (TestSuite), absolute_tolerance (float),
            detail (bool) - True: per-test details (call, expected, actual, traceback),
            config (ExperimentConfig).
    Output: report dict (see module docstring).
    """
    test_count = len(suite.inputs)
    budget_seconds = min(60.0, sum(suite.time_limits)) + 1.0
    job = dict(mode="check", code=code, entry_point=entry_point, inputs=suite.inputs,
               expected=suite.expected, time_limits=suite.time_limits, atol=absolute_tolerance,
               max_timeouts=test_count if detail else config.max_timeouts_hidden, budget=budget_seconds,
               detail=detail, memory_limit_gb=config.memory_limit_gb, load_time_limit=5.0)
    raw_result = run_job(job, hard_timeout_seconds=budget_seconds + 20.0)
    report = {"n_total": test_count, "n_pass": 0, "all_pass": False, "status": None,
              "error": None, "counts": {}, "tests": []}
    if raw_result is None:
        report.update(status="crashed", error={"type": "Crashed", "traceback": [],
                      "message": "The test process was killed (time or memory limit)."})
    elif raw_result["status"] != "ran":
        report.update(status=raw_result["status"], error=raw_result.get("error"))
    else:
        tests = raw_result["tests"]
        passed_count = sum(test["status"] == "pass" for test in tests)
        report.update(status="pass" if passed_count == test_count else "fail", n_pass=passed_count,
                      all_pass=passed_count == test_count,
                      counts=dict(Counter(test["status"] for test in tests)),
                      tests=tests if detail else [])
    return report


def evaluate_batch(items: List[Tuple[str, Any]], config: ExperimentConfig,
                   hidden_detail: bool = False) -> List[Dict[str, dict]]:
    """Run visible and hidden tests for many solutions in parallel.

    Input:  items (List[(code, CodingProblem)]), config (ExperimentConfig),
            hidden_detail (bool) - also return per-test details for the hidden suite
            (only needed by the use_all_tests condition).
    Output: List[{"visible": report, "hidden": report}] aligned with items.
    """
    jobs = [(code, problem, split) for code, problem in items for split in ("visible", "hidden")]

    def run_one(job):
        code, problem, split = job
        suite = problem.visible if split == "visible" else problem.hidden
        return run_tests(code, problem.function_name, suite, problem.absolute_tolerance,
                         detail=(split == "visible" or hidden_detail), config=config)

    with ThreadPoolExecutor(max_workers=config.n_workers) as pool:
        reports = list(pool.map(run_one, jobs))
    return [{"visible": reports[2 * index], "hidden": reports[2 * index + 1]} for index in range(len(items))]


def compute_reference_outputs(canonical_solution: str, entry_point: str, inputs: List[list],
                              per_case_timeout_seconds: float = 10.0,
                              max_output_bytes: int = 1_000_000) -> Optional[dict]:
    """Run the canonical solution to get expected outputs and reference times.

    Input:  canonical_solution (str), entry_point (str), inputs (List[list]),
            per_case_timeout_seconds (float), max_output_bytes (int) - larger outputs are dropped.
    Output: {"outputs", "times", "ok"} aligned with inputs ("ok" False where the reference
            raised, timed out, or produced an unpicklable / oversized output), or None if the run failed.
    """
    job = dict(mode="trusted", code=canonical_solution, entry_point=entry_point, inputs=inputs,
               memory_limit_gb=8.0, load_time_limit=20.0, per_case_timeout=per_case_timeout_seconds,
               max_output_bytes=max_output_bytes)
    result = run_job(job, hard_timeout_seconds=600)
    if result is None or result["status"] != "ran":
        return None
    return {"outputs": result["outputs"], "times": result["times"], "ok": result["ok"]}
