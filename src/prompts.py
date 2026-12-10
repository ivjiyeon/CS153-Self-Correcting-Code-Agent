"""Prompts for three styles, applied to every method (full grid):
  base   - reply with code only (the default; every run uses it unless another style is requested),
  style1 - reason step by step, then give the code           (this style was previously called 'cot'),
  style2 - 'Thought:' followed by the code; test results arrive as an 'Observation:'
           (this style was previously called 'react').

The METHOD names (single_shot, reflection, best_of_n, react) are NOT styles and are unchanged:
'react' is still the name of the repair-with-test-feedback method.

Every method starts from the same initial prompt. Multi-round methods keep the FULL
conversation history: each new round appends the model's previous reply and one new user
message (test feedback for repair, a self-review request for reflection).

Print sample prompts (no GPU or data needed):
    python -m src.prompts                          # base style
    python -m src.prompts --prompt_style style1    # one other style
    python -m src.prompts --prompt_style all       # every style
    python -m src.prompts --full_history           # also show the earlier turns of each chat"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

if __package__ in (None, ""):  # started as `python src/prompts.py`: make the `src` package importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ExperimentConfig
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


def observation_message(feedback_text: str, prompt_style: str) -> str:
    """User message that reports test feedback and asks for a fix.

    Input:  feedback_text (str), prompt_style (str). Output: str.
    """
    label = FEEDBACK_LABELS[prompt_style]
    request = ("Think about what went wrong, then fix the code. " if prompt_style != "base"
               else "Fix the code. ")
    return (f"{label}: I ran your code on the tests.\n{feedback_text}\n\n"
            f"{request}{style_ending(prompt_style)}")


def reflection_message(prompt_style: str) -> str:
    """User message asking for a self-review WITHOUT any test results.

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


def build_chat(method: str, problem: CodingProblem, history: List[dict], level: Optional[str],
               config: ExperimentConfig) -> List[Dict[str, str]]:
    """Full conversation for the next round.

    Input:  method (str) - 'react' (repair) or 'reflection', problem (CodingProblem),
            history (List[dict]) - this problem's attempts so far, single-shot first,
            level (str or None) - feedback level for repair, config (ExperimentConfig).
    Output: List[dict] chat messages ending with the new user request.
    """
    messages = initial_messages(problem, config.prompt_style)
    for attempt in history:
        messages.append({"role": "assistant", "content": attempt["raw_output"]})
        if method == "react":
            feedback_text = feedback_text_for_attempt(attempt, level, config)
            messages.append({"role": "user", "content": observation_message(feedback_text, config.prompt_style)})
        elif method == "reflection":
            messages.append({"role": "user", "content": reflection_message(config.prompt_style)})
        else:
            raise ValueError(method)
    return messages


def format_chat(messages: List[Dict[str, str]], only_last_message: bool = False) -> str:
    """Readable text of a chat, one '[ROLE]' block per message.

    Input:  messages (List[dict]) - chat messages, only_last_message (bool) - show only the
            final (newly added) message. Output: str.
    """
    shown_messages = messages[-1:] if only_last_message else messages
    return "\n\n".join(f"[{message['role'].upper()}]\n{message['content']}" for message in shown_messages)


# ----------------------------------------------------------------------------------------------
# Sample prompts (used by main; no data, GPU or model needed)
# ----------------------------------------------------------------------------------------------
SAMPLE_CODE = "def minimum(a, b):\n    return max(a, b)"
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
        visible_tests=["assert minimum(1, 2) == 1", "assert minimum(-5, -4) == -5", "assert minimum(0, 0) == 0"],
        visible=empty_suite,
        hidden=empty_suite,
        reference_solution="def minimum(a, b):\n    return min(a, b)",
    )


def build_sample_failed_attempt(prompt_style: str) -> dict:
    """A made-up wrong first attempt with a visible-test report in the sandbox's format, so the
    feedback messages can be shown for every level.

    Input:  prompt_style (str). Output: dict shaped like a stored record (raw_output, code, visible_report).
    """
    visible_report = {
        "n_total": 3, "n_pass": 1, "all_pass": False, "status": "fail", "error": None,
        "tests": [
            {"i": 0, "status": "wrong", "input": "minimum(1, 2)", "expected": "1", "actual": "2"},
            {"i": 1, "status": "wrong", "input": "minimum(-5, -4)", "expected": "-5", "actual": "-4"},
            {"i": 2, "status": "pass", "input": "minimum(0, 0)", "expected": "0"},
        ],
    }
    raw_output = f"{SAMPLE_REPLY_INTRO[prompt_style]}```python\n{SAMPLE_CODE}\n```"
    return {"raw_output": raw_output, "code": SAMPLE_CODE, "visible_report": visible_report}


def render_sample_prompts(prompt_style: str, show_full_history: bool = False) -> str:
    """All prompts of one style, as they are sent to the model: the BASE prompt, the
    self-reflection prompt and the ReAct repair prompt at every feedback level.

    Input:  prompt_style (str), show_full_history (bool) - print the earlier turns of the
            reflection / repair chats too (otherwise only the newly added user message).
    Output: str.
    """
    check_prompt_style(prompt_style)
    problem = build_sample_problem()
    history = [build_sample_failed_attempt(prompt_style)]
    config = ExperimentConfig(prompt_style=prompt_style)
    new_message_note = ("full chat" if show_full_history
                        else "only the new user message; it follows the BASE prompt and the model's reply")

    sections = [("BASE - single-shot / best-of-N prompt (full chat)",
                 format_chat(initial_messages(problem, prompt_style)))]
    reflection_chat = build_chat("reflection", problem, history, None, config)
    sections.append((f"SELF-REFLECTION, round 1 ({new_message_note})",
                     format_chat(reflection_chat, only_last_message=not show_full_history)))
    for feedback_level in FEEDBACK_LEVELS:
        repair_chat = build_chat("react", problem, history, feedback_level, config)
        sections.append((f"REACT REPAIR, round 1, feedback level '{feedback_level}' ({new_message_note})",
                         format_chat(repair_chat, only_last_message=not show_full_history)))

    banner = f"{'=' * 20} PROMPT STYLE: {prompt_style} {'=' * 20}"
    return banner + "".join(f"\n\n--- {title} ---\n{body}" for title, body in sections)


def parse_arguments() -> argparse.Namespace:
    """Command-line options. Input: none (sys.argv). Output: argparse.Namespace."""
    parser = argparse.ArgumentParser(description="Print sample prompts for the chosen prompt style(s).")
    parser.add_argument("--prompt_style", default=DEFAULT_PROMPT_STYLE, choices=PROMPT_STYLES + ["all"],
                        help="style to print (default: base); 'all' prints every style")
    parser.add_argument("--full_history", action="store_true",
                        help="print the complete chat of reflection / repair rounds, not just the new message")
    return parser.parse_args()


def main() -> None:
    """Print the sample prompts of one style (default base) or of all styles.
    Input: CLI args. Output: text on stdout."""
    arguments = parse_arguments()
    styles = PROMPT_STYLES if arguments.prompt_style == "all" else [arguments.prompt_style]
    for prompt_style in styles:
        print(render_sample_prompts(prompt_style, show_full_history=arguments.full_history))
        print()


if __name__ == "__main__":
    main()
