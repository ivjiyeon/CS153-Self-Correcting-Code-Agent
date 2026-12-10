"""Prompts for three styles, applied to every method (full grid):
  base   - reply with code only (the default; every run uses it unless another style is requested),
  style1 - reason step by step, then give the code           (this style was previously called 'cot'),
  style2 - 'Thought:' followed by the code; test results arrive as an 'Observation:'
           (this style was previously called 'react').

The METHOD names (single_shot, reflection, best_of_n, react) are NOT styles and are unchanged:
'react' is still the name of the repair-with-test-feedback method.

Every method starts from the same round-0 prompt. In reflection and repair rounds the earlier attempts
are shown to the model in one of three HISTORY modes (config.history_mode; the method prompt, i.e.
the review request or the test feedback plus 'Fix the code', is worded the same in all of them):

  latest (default)  system + ONE user message: initial prompt, 'Latest Code' (for repair followed by its
                    test feedback), method prompt
  flat_history      system + ONE user message: initial prompt, 'Previous Code 1..n' (for repair each
                    followed by the test feedback on that code), method prompt        (--flat-history)
  full_history      system + initial prompt + every attempt as an ASSISTANT turn, each followed by its
                    method prompt - the full multi-turn conversation                   (--full-history)

latest and flat_history are the same single-message format; latest just shows only the newest attempt.

Print sample prompts (no GPU or data needed; the sample shows the prompt of round 2, i.e. 2 earlier attempts):
    python -m src.prompts                              # base style, latest history
    python -m src.prompts --full-history               # full history ('--flat-history' for flat history)
    python -m src.prompts --all-histories              # all three history modes
    python -m src.prompts --prompt_style style1        # another style ('all' prints every style)
    python -m src.prompts --previous_attempts 4        # prompt of a later round
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

if __package__ in (None, ""):  # started as `python src/prompts.py`: make the `src` package importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (DEFAULT_HISTORY_MODE, HISTORY_MODES, ExperimentConfig, add_history_arguments,
                        history_modes_from_arguments)
from src.data_loading import CodingProblem, TestSuite
from src.feedback import FEEDBACK_LEVELS, format_feedback

PROMPT_STYLES = ["base", "style1", "style2"]
DEFAULT_PROMPT_STYLE = "base"
LEGACY_STYLE_NAMES = {"cot": "style1", "react": "style2"}   # old name -> new name (for error messages)
SYSTEM_PROMPT = "You are an expert Python programmer."

REPLY_FORMATS = {
    "base": "Reply with one ```python code block containing the complete code, and nothing else.",
    "style1": ("Think step by step, then end your reply with one ```python code block "
               "containing the complete code."),
    "style2": ("Reply in exactly this format:\nThought: <your reasoning>\n"
               "```python\n<the complete code>\n```"),
}
FEEDBACK_LABELS = {"base": "Test results", "style1": "Test results", "style2": "Observation"}


def check_prompt_style(prompt_style: str) -> None:
    """Raise a helpful error for an unknown style name.

    Input:  prompt_style (str). Output: None (raises ValueError if the name is not in PROMPT_STYLES;
            the message points out the new name when an old name such as 'cot' is given).
    """
    if prompt_style in PROMPT_STYLES:
        return
    renamed_hint = (f" ('{prompt_style}' was renamed to '{LEGACY_STYLE_NAMES[prompt_style]}')"
                    if prompt_style in LEGACY_STYLE_NAMES else "")
    raise ValueError(f"Unknown prompt_style {prompt_style!r}; choose from {PROMPT_STYLES}{renamed_hint}")


def style_ending(prompt_style: str) -> str:
    """The style ending: the reply-format instruction that closes every user message.

    Input:  prompt_style (str) - one of PROMPT_STYLES. Output: str.
    """
    check_prompt_style(prompt_style)
    return REPLY_FORMATS[prompt_style]


def problem_text(problem: CodingProblem) -> str:
    """Task description plus the visible tests written as assert lines.

    Input:  problem (CodingProblem). Output: str.
    """
    return (problem.description + "\n\nYour code should pass these tests:\n```python\n"
            + "\n".join(problem.visible_tests) + "\n```")


def initial_messages(problem: CodingProblem, prompt_style: str) -> List[Dict[str, str]]:
    """Chat messages of the first attempt (single-shot / best-of-N).

    Input:  problem (CodingProblem), prompt_style (str).
    Output: List[dict] chat messages (system + user).
    """
    task_instruction = (f"\n\nWrite the Python function `{problem.function_name}`. "
                        f"Include any imports it needs and do not include test code. "
                        f"{style_ending(prompt_style)}")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem_text(problem) + task_instruction}]


def repair_request(prompt_style: str) -> str:
    """The closing request of a repair round (same words in every history mode).

    Input:  prompt_style (str). Output: str, e.g. 'Fix the code. Reply with one ```python ...'.
    """
    request = ("Think about what went wrong, then fix the code. " if prompt_style != "base"
               else "Fix the code. ")
    return f"{request}{style_ending(prompt_style)}"


def observation_message(feedback_text: str, prompt_style: str) -> str:
    """User message that reports test feedback on the previous reply and asks for a fix
    (latest and full_history modes).

    Input:  feedback_text (str), prompt_style (str). Output: str.
    """
    label = FEEDBACK_LABELS[prompt_style]
    return f"{label}: I ran your code on the tests.\n{feedback_text}\n\n{repair_request(prompt_style)}"


def reflection_message(prompt_style: str) -> str:
    """User message asking for a self-review WITHOUT any test results (same words in every history mode).

    Input:  prompt_style (str). Output: str.
    """
    reasoning = "" if prompt_style == "base" else "Reason step by step about whether it is correct. "
    return ("Review your code above against the problem description and the tests, without running it. "
            f"{reasoning}If you find a mistake, fix it; if you believe it is correct, return it unchanged. "
            + style_ending(prompt_style))


def feedback_report_of(record: dict) -> dict:
    """The report feedback is built from: the combined visible+hidden report for the
    use_all_tests condition, otherwise the visible report.

    Input:  record (dict) - one stored attempt. Output: report dict.
    """
    return record.get("feedback_report") or record["visible_report"]


def feedback_text_for_attempt(attempt: dict, level: str, config: ExperimentConfig) -> str:
    """The feedback text the model is shown about one earlier attempt (ReAct repair).

    Input:  attempt (dict) - one stored attempt, level (str) - one of FEEDBACK_LEVELS,
            config (ExperimentConfig). Output: str.
    """
    return format_feedback(feedback_report_of(attempt), level, config.max_feedback_tests)


def build_chat_turns(method: str, problem: CodingProblem, attempts: List[dict], level: Optional[str],
                     config: ExperimentConfig) -> List[Dict[str, str]]:
    """Multi-turn conversation: system, initial prompt, then for each given attempt the model's reply
    followed by the method prompt (review request, or test feedback + 'Fix the code').
    Used for history 'full_history' only.

    Input:  method (str) - 'react' (repair) or 'reflection', problem (CodingProblem),
            attempts (List[dict]) - the stored attempts to show, oldest first,
            level (str or None) - feedback level for repair, config (ExperimentConfig).
    Output: List[dict] chat messages ending with the new user request.
    """
    messages = initial_messages(problem, config.prompt_style)
    for attempt in attempts:
        messages.append({"role": "assistant", "content": attempt["raw_output"]})
        if method == "react":
            feedback_text = feedback_text_for_attempt(attempt, level, config)
            messages.append({"role": "user", "content": observation_message(feedback_text, config.prompt_style)})
        elif method == "reflection":
            messages.append({"role": "user", "content": reflection_message(config.prompt_style)})
        else:
            raise ValueError(method)
    return messages


def build_single_message_chat(method: str, problem: CodingProblem, history: List[dict], level: Optional[str],
                              config: ExperimentConfig, latest_only: bool) -> List[Dict[str, str]]:
    """System message + ONE user message holding the initial prompt, the earlier code and the method
    prompt. flat_history (latest_only=False) lists every earlier attempt as 'Previous Code k'; latest
    (latest_only=True) lists only the newest one as 'Latest Code'. For repair each code is followed by
    the test feedback on that code. The code shown is the code that was actually tested.

    Input:  method (str) - 'react' (repair) or 'reflection', problem (CodingProblem),
            history (List[dict]) - all attempts so far, oldest first,
            level (str or None) - feedback level for repair, config (ExperimentConfig),
            latest_only (bool) - show only the newest attempt.
    Output: List[dict] - [system message, user message].
    """
    system_message, first_user_message = initial_messages(problem, config.prompt_style)
    sections = [first_user_message["content"]]
    first_number = len(history) if latest_only else 1
    for attempt_number, attempt in enumerate(history[-1:] if latest_only else history, start=first_number):
        code_label = "Latest Code" if latest_only else f"Previous Code {attempt_number}"
        section = f"{code_label}:\n```python\n{attempt['code'].strip()}\n```"
        if method == "react":
            feedback_text = feedback_text_for_attempt(attempt, level, config)
            section += f"\n{FEEDBACK_LABELS[config.prompt_style]} for {code_label}:\n{feedback_text}"
        elif method != "reflection":
            raise ValueError(method)
        sections.append(section)
    sections.append(repair_request(config.prompt_style) if method == "react"
                    else reflection_message(config.prompt_style))
    return [system_message, {"role": "user", "content": "\n\n".join(sections)}]


def build_chat(method: str, problem: CodingProblem, history: List[dict], level: Optional[str],
               config: ExperimentConfig) -> List[Dict[str, str]]:
    """Prompt for the next round, packaged according to config.history_mode.

    Input:  method (str) - 'react' (repair) or 'reflection', problem (CodingProblem),
            history (List[dict]) - this problem's attempts so far, single-shot first,
            level (str or None) - feedback level for repair, config (ExperimentConfig).
    Output: List[dict] chat messages ending with the new user request.
    """
    if config.history_mode == "latest":
        return build_single_message_chat(method, problem, history, level, config, latest_only=True)
    if config.history_mode == "flat_history":
        return build_single_message_chat(method, problem, history, level, config, latest_only=False)
    if config.history_mode == "full_history":
        return build_chat_turns(method, problem, history, level, config)
    raise ValueError(f"Unknown history_mode {config.history_mode!r}; choose from {HISTORY_MODES}")


def format_chat(messages: List[Dict[str, str]]) -> str:
    """Readable text of a chat, one '[ROLE]' block per message.

    Input:  messages (List[dict]) - chat messages. Output: str.
    """
    return "\n\n".join(f"[{message['role'].upper()}]\n{message['content']}" for message in messages)


# ----------------------------------------------------------------------------------------------
# Sample prompts (used by main; no data, GPU or model needed)
# ----------------------------------------------------------------------------------------------
SAMPLE_CASES = [((1, 2), 1), ((-5, -4), -5), ((0, 0), 0)]          # (arguments, expected) of the 3 visible tests
SAMPLE_WRONG_ATTEMPTS = [                                            # (function body, the same as a callable)
    ("return max(a, b)", lambda a, b: max(a, b)),
    ("return a + b", lambda a, b: a + b),
    ("return a * b", lambda a, b: a * b),
]
SAMPLE_REPLY_INTRO = {
    "base": "",
    "style1": "The function must return the smaller of the two numbers, so I compare them.\n\n",
    "style2": "Thought: Return the smaller of the two numbers.\n",
}


def build_sample_problem() -> CodingProblem:
    """A small made-up problem in the MBPP+ format (3 visible tests).

    Input: none. Output: CodingProblem (hidden suite left empty).
    """
    empty_suite = TestSuite(inputs=[], expected=[], time_limits=[])
    return CodingProblem(
        task_id="sample/1",
        description="Write a python function to find the minimum of two numbers.",
        function_name="minimum",
        absolute_tolerance=0.0,
        visible_tests=[f"assert minimum({a}, {b}) == {expected}" for (a, b), expected in SAMPLE_CASES],
        visible=empty_suite,
        hidden=empty_suite,
        reference_solution="def minimum(a, b):\n    return min(a, b)",
    )


def build_sample_failed_attempt(prompt_style: str, attempt_index: int = 0) -> dict:
    """A made-up wrong attempt with a visible-test report in the sandbox's format, so the feedback
    messages can be shown for every level. Different attempt indexes give different wrong codes.

    Input:  prompt_style (str), attempt_index (int, 0 = first attempt; the list of wrong codes repeats).
    Output: dict shaped like a stored record (raw_output, code, visible_report).
    """
    function_body, function = SAMPLE_WRONG_ATTEMPTS[attempt_index % len(SAMPLE_WRONG_ATTEMPTS)]
    code = f"def minimum(a, b):\n    {function_body}"
    tests = []
    for test_index, ((first, second), expected) in enumerate(SAMPLE_CASES):
        actual = function(first, second)
        test = {"i": test_index, "status": "pass" if actual == expected else "wrong",
                "input": f"minimum({first}, {second})", "expected": str(expected)}
        if actual != expected:
            test["actual"] = str(actual)
        tests.append(test)
    n_pass = sum(test["status"] == "pass" for test in tests)
    visible_report = {"n_total": len(tests), "n_pass": n_pass, "all_pass": n_pass == len(tests),
                      "status": "fail", "error": None, "tests": tests}
    raw_output = f"{SAMPLE_REPLY_INTRO[prompt_style]}```python\n{code}\n```"
    return {"raw_output": raw_output, "code": code, "visible_report": visible_report}


def render_sample_prompts(prompt_style: str, history_mode: str, previous_attempts: int = 2) -> str:
    """The prompts of one style under one history mode, exactly as sent to the model: the round-0
    prompt, then the reflection prompt and the ReAct repair prompt at every feedback level for the
    round that follows `previous_attempts` earlier attempts.

    Input:  prompt_style (str), history_mode (str), previous_attempts (int >= 1) - earlier attempts
            (the printed prompt is the one for round number `previous_attempts`).
    Output: str.
    """
    check_prompt_style(prompt_style)
    problem = build_sample_problem()
    history = [build_sample_failed_attempt(prompt_style, index) for index in range(previous_attempts)]
    config = ExperimentConfig(prompt_style=prompt_style, history_mode=history_mode)
    sections = [("ROUND 0 - single-shot / best-of-N prompt", format_chat(initial_messages(problem, prompt_style))),
                (f"SELF-REFLECTION prompt, round {previous_attempts}",
                 format_chat(build_chat("reflection", problem, history, None, config)))]
    for feedback_level in FEEDBACK_LEVELS:
        sections.append((f"REACT REPAIR prompt, round {previous_attempts}, feedback level '{feedback_level}'",
                         format_chat(build_chat("react", problem, history, feedback_level, config))))
    banner = f"{'=' * 12} PROMPT STYLE: {prompt_style} | HISTORY: {history_mode} {'=' * 12}"
    return banner + "".join(f"\n\n--- {title} ---\n{body}" for title, body in sections)


def parse_arguments() -> argparse.Namespace:
    """Command-line options. Input: none (sys.argv). Output: argparse.Namespace."""
    parser = argparse.ArgumentParser(description="Print sample prompts for the chosen style and history mode.")
    parser.add_argument("--prompt_style", default=DEFAULT_PROMPT_STYLE, choices=PROMPT_STYLES + ["all"],
                        help="style to print (default: base); 'all' prints every style")
    parser.add_argument("--previous_attempts", type=int, default=2,
                        help="number of earlier attempts in the sample = the round number (default 2)")
    add_history_arguments(parser, allow_all=True)
    return parser.parse_args()


def main() -> None:
    """Print sample prompts of one style (default base) or all styles, for the chosen history mode
    (default latest). Input: CLI args. Output: text on stdout."""
    arguments = parse_arguments()
    styles = PROMPT_STYLES if arguments.prompt_style == "all" else [arguments.prompt_style]
    for prompt_style in styles:
        for history_mode in history_modes_from_arguments(arguments):
            print(render_sample_prompts(prompt_style, history_mode, arguments.previous_attempts))
            print()


if __name__ == "__main__":
    main()
