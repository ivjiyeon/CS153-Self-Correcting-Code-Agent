"""Turns a visible-test report into the feedback message. The three levels control how much
information leaks from the tests (research question 3). The visible tests are already in
the prompt, so levels differ in how directly the failure is pinpointed:

  pass_fail           how many tests failed
  traceback           + which tests failed, with the error type and traceback (no values)
  expected_vs_actual  + the exact call, the value it returned and the expected value"""
from typing import Optional

FEEDBACK_LEVELS = ["pass_fail", "traceback", "expected_vs_actual"]


def format_feedback(report: dict, level: str, max_failing_tests: int = 3) -> str:
    """Build the feedback message for one report.

    Input:  report (dict) - report from sandbox.run_tests (detail=True) or a merged
            visible+hidden report, level (str) - one of FEEDBACK_LEVELS,
            max_failing_tests (int) - cap on failing tests described.
    Output: str - the feedback text.
    """
    assert level in FEEDBACK_LEVELS, f"unknown feedback level {level!r}"
    total_count = report["n_total"]
    failed_count = total_count - report["n_pass"]
    if report["status"] == "pass":
        return f"All {total_count} tests passed."
    lines = [f"Your solution failed {failed_count} of {total_count} tests."]
    if level == "pass_fail":
        return lines[0]

    error = report.get("error") or {}
    if report["status"] == "syntax_error":
        lines.append(f"SyntaxError on line {error.get('line')}: {error.get('message')}")
        if error.get("text"):
            lines.append(f"    {error['text']}")
        return "\n".join(lines)
    if report["status"] in ("load_error", "missing_function", "crashed"):
        lines.append("The code failed before any test could run.")
        lines.append(f"{error.get('type')}: {error.get('message')}")
        lines += [f"    {frame}" for frame in error.get("traceback", [])]
        return "\n".join(lines)

    failing_tests = [test for test in report["tests"] if test["status"] != "pass"][:max_failing_tests]
    for test in failing_tests:
        heading = f"Test {test['i'] + 1}" + (f": {test['input']}" if level == "expected_vs_actual" else "")
        if test["status"] == "wrong":
            if level == "traceback":
                lines.append(f"{heading} - AssertionError: the returned value did not match the expected value.")
            else:
                lines.append(f"{heading} returned {test['actual']}, expected {test['expected']}.")
        elif test["status"] == "error":
            test_error = test.get("error", {})
            lines.append(f"{heading} - {test_error.get('type')}: {test_error.get('message')}"
                         + (f" (expected {test['expected']})" if level == "expected_vs_actual" else ""))
            lines += [f"    {frame}" for frame in test_error.get("traceback", [])]
        elif test["status"] == "timeout":
            lines.append(f"{heading} - Timeout: the function did not finish in time (possibly an infinite loop)."
                         + (f" Expected {test['expected']}." if level == "expected_vs_actual" else ""))
        else:
            lines.append(f"{heading} - not run (time budget exhausted).")
    return "\n".join(lines)


def merge_reports(visible_report: dict, hidden_report: dict) -> dict:
    """Combine visible and hidden reports (feedback source of the use_all_tests condition).

    Input:  visible_report (dict), hidden_report (dict) - the hidden report must have been
            produced with detail=True.
    Output: report dict with summed counts; hidden test indices continue after the visible ones.
    """
    total_count = visible_report["n_total"] + hidden_report["n_total"]
    passed_count = visible_report["n_pass"] + hidden_report["n_pass"]
    status, error = None, None
    for part in (visible_report, hidden_report):
        if part["status"] not in ("pass", "fail"):
            status, error = part["status"], part["error"]
            break
    if status is None:
        status = "pass" if passed_count == total_count else "fail"
    hidden_tests = [dict(test, i=test["i"] + visible_report["n_total"]) for test in hidden_report["tests"]]
    return {"n_total": total_count, "n_pass": passed_count, "all_pass": passed_count == total_count,
            "status": status, "error": error, "tests": visible_report["tests"] + hidden_tests}


def compact_report(report: dict, keep_tests: int) -> dict:
    """Shrink a report for storage: keep only the first failing tests.

    Input:  report (dict), keep_tests (int). Output: report dict with at most keep_tests tests.
    """
    failing_tests = [test for test in report["tests"] if test["status"] != "pass"][:keep_tests]
    return dict(report, tests=failing_tests)
