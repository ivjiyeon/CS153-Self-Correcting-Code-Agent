"""Prompts for three styles, applied to every method (full grid):
  base  - reply with code only,
  cot   - reason step by step, then give code,
  react - ReAct: 'Thought:' followed by the code; test results arrive as an 'Observation:'.

Every method starts from the same initial prompt. Multi-round methods keep the FULL
conversation history: each new round appends the model's previous reply and one new user
message (test feedback for repair, a self-review request for reflection)."""
from typing import Dict, List, Optional

from src.config import ExperimentConfig
from src.data_loading import CodingProblem
from src.feedback import format_feedback

PROMPT_STYLES = ["base", "cot", "react"]
SYSTEM_PROMPT = "You are an expert Python programmer."

REPLY_FORMATS = {
    "base": "Reply with one ```python code block containing the complete code, and nothing else.",
    "cot": ("Think step by step, then end your reply with one ```python code block "
            "containing the complete code."),
    "react": ("Reply in exactly this format:\nThought: <your reasoning>\n"
              "```python\n<the complete code>\n```"),
}
FEEDBACK_LABELS = {"base": "Test results", "cot": "Test results", "react": "Observation"}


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
                        f"{REPLY_FORMATS[prompt_style]}")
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
            f"{request}{REPLY_FORMATS[prompt_style]}")


def reflection_message(prompt_style: str) -> str:
    """User message asking for a self-review WITHOUT any test results.

    Input:  prompt_style (str). Output: str.
    """
    reasoning = "" if prompt_style == "base" else "Reason step by step about whether it is correct. "
    return ("Review your code above against the problem description and the tests, without running it. "
            f"{reasoning}If you find a mistake, fix it; if you believe it is correct, return it unchanged. "
            + REPLY_FORMATS[prompt_style])


def feedback_report_of(record: dict) -> dict:
    """The report feedback is built from: the combined visible+hidden report for the
    use_all_tests condition, otherwise the visible report.

    Input:  record (dict) - one stored attempt. Output: report dict.
    """
    return record.get("feedback_report") or record["visible_report"]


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
            feedback_text = format_feedback(feedback_report_of(attempt), level, config.max_feedback_tests)
            messages.append({"role": "user", "content": observation_message(feedback_text, config.prompt_style)})
        elif method == "reflection":
            messages.append({"role": "user", "content": reflection_message(config.prompt_style)})
        else:
            raise ValueError(method)
    return messages
