"""Checks for the prompt styles. Run from the project folder: python -m pytest tests"""
import pytest

from src.config import ExperimentConfig
from src.prompts import (DEFAULT_PROMPT_STYLE, PROMPT_STYLES, build_chat, build_sample_failed_attempt,
                         build_sample_problem, initial_messages, render_sample_prompts, style_ending)


def test_style_names_and_default():
    assert PROMPT_STYLES == ["base", "style1", "style2"]
    assert DEFAULT_PROMPT_STYLE == "base" and ExperimentConfig().prompt_style == "base"


def test_old_style_names_are_rejected_with_a_hint():
    with pytest.raises(ValueError, match="renamed to 'style1'"):
        style_ending("cot")
    with pytest.raises(ValueError, match="renamed to 'style2'"):
        style_ending("react")


def test_each_style_keeps_its_original_text():
    assert "nothing else" in style_ending("base")
    assert "Think step by step" in style_ending("style1")
    assert "Thought: <your reasoning>" in style_ending("style2")


def test_every_user_message_ends_with_the_style_ending():
    problem = build_sample_problem()
    for style in PROMPT_STYLES:
        config = ExperimentConfig(prompt_style=style)
        history = [build_sample_failed_attempt(style)]
        chats = [initial_messages(problem, style), build_chat("reflection", problem, history, None, config),
                 build_chat("react", problem, history, "pass_fail", config)]
        for chat in chats:
            assert chat[-1]["role"] == "user" and chat[-1]["content"].endswith(style_ending(style))


def test_observation_label_only_for_style2():
    problem, results = build_sample_problem(), {}
    for style in PROMPT_STYLES:
        config = ExperimentConfig(prompt_style=style)
        chat = build_chat("react", problem, [build_sample_failed_attempt(style)], "pass_fail", config)
        results[style] = chat[-1]["content"]
    assert results["style2"].startswith("Observation:")
    assert results["base"].startswith("Test results:") and results["style1"].startswith("Test results:")


def test_sample_prompt_printout_covers_all_methods_and_levels():
    text = render_sample_prompts("base")
    for expected in ("BASE - single-shot / best-of-N prompt", "SELF-REFLECTION", "'pass_fail'",
                     "'traceback'", "'expected_vs_actual'"):
        assert expected in text
