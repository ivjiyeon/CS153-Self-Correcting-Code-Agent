"""Checks for the prompt styles and the three history modes. Run from the project folder: python -m pytest tests"""
import argparse

import pytest

from src.config import (DEFAULT_HISTORY_MODE, HISTORY_MODES, ExperimentConfig, add_history_arguments,
                        history_modes_from_arguments)
from src.prompts import (PROMPT_STYLES, build_chat, build_sample_failed_attempt, build_sample_problem,
                         initial_messages, reflection_message, render_sample_prompts, repair_request, style_ending)

PROBLEM = build_sample_problem()


def make_history(style: str, attempts: int) -> list:
    return [build_sample_failed_attempt(style, index) for index in range(attempts)]


def make_chat(method: str, style: str, mode: str, attempts: int, level: str = "expected_vs_actual") -> list:
    config = ExperimentConfig(prompt_style=style, history_mode=mode)
    return build_chat(method, PROBLEM, make_history(style, attempts), None if method == "reflection" else level, config)


def test_style_names_and_default():
    assert PROMPT_STYLES == ["base", "style1", "style2"]
    assert ExperimentConfig().prompt_style == "base"


def test_old_style_names_are_rejected_with_a_hint():
    with pytest.raises(ValueError, match="renamed to 'style1'"):
        style_ending("cot")
    with pytest.raises(ValueError, match="renamed to 'style2'"):
        style_ending("react")


def test_each_style_keeps_its_original_text():
    assert "nothing else" in style_ending("base")
    assert "Think step by step" in style_ending("style1")
    assert "Thought: <your reasoning>" in style_ending("style2")


def test_default_history_is_latest_and_results_go_to_their_own_folder():
    assert DEFAULT_HISTORY_MODE == "latest" and ExperimentConfig().history_mode == "latest"
    for mode in HISTORY_MODES:
        config = ExperimentConfig(history_mode=mode, prompt_style="style1", split="dev",
                                  model_name="Qwen/Qwen2.5-7B-Instruct")
        assert config.results_directory.parts[-5:] == ("results", "Qwen2.5-7B-Instruct", mode, "style1", "dev")


def test_history_flags():
    parser = argparse.ArgumentParser()
    add_history_arguments(parser, allow_all=True)
    assert history_modes_from_arguments(parser.parse_args([])) == ["latest"]
    assert history_modes_from_arguments(parser.parse_args(["--full-history"])) == ["full_history"]
    assert history_modes_from_arguments(parser.parse_args(["--flat-history"])) == ["flat_history"]
    assert history_modes_from_arguments(parser.parse_args(["--all-histories"])) == HISTORY_MODES
    with pytest.raises(SystemExit):
        parser.parse_args(["--full-history", "--flat-history"])


@pytest.mark.parametrize("method", ["reflection", "react"])
def test_latest_is_one_user_message_with_only_the_latest_code(method):
    chat = make_chat(method, "base", "latest", attempts=3)
    assert [message["role"] for message in chat] == ["system", "user"]      # no assistant turn
    content = chat[1]["content"]
    assert content.startswith(initial_messages(PROBLEM, "base")[1]["content"])
    assert "Latest Code:" in content and "a * b" in content
    assert "Previous Code" not in content and "max(a, b)" not in content and "a + b" not in content
    if method == "react":
        assert "Test results for Latest Code:" in content


@pytest.mark.parametrize("method", ["reflection", "react"])
def test_full_history_shows_every_attempt_and_method_prompt(method):
    chat = make_chat(method, "base", "full_history", attempts=3)
    assert [message["role"] for message in chat] == ["system", "user"] + ["assistant", "user"] * 3
    assert all(code in str(chat) for code in ("max(a, b)", "a + b", "a * b"))


@pytest.mark.parametrize("method", ["reflection", "react"])
def test_flat_history_is_one_user_message_with_all_codes(method):
    chat = make_chat(method, "base", "flat_history", attempts=3)
    assert [message["role"] for message in chat] == ["system", "user"]
    content = chat[1]["content"]
    assert content.startswith(initial_messages(PROBLEM, "base")[1]["content"])
    positions = [content.index(f"Previous Code {number}:") for number in (1, 2, 3)]
    assert positions == sorted(positions)
    assert "Previous Code 4" not in content
    if method == "react":   # each code is followed by the feedback on that code
        assert content.index("Previous Code 1:") < content.index("Test results for Previous Code 1:") < positions[1]


@pytest.mark.parametrize("mode", HISTORY_MODES)
@pytest.mark.parametrize("style", PROMPT_STYLES)
def test_method_prompt_is_worded_the_same_in_every_mode(mode, style):
    assert make_chat("reflection", style, mode, 2)[-1]["content"].endswith(reflection_message(style))
    assert make_chat("react", style, mode, 2)[-1]["content"].endswith(repair_request(style))
    assert make_chat("react", style, mode, 2)[-1]["role"] == "user"


def test_observation_label_only_for_style2():
    for style in PROMPT_STYLES:
        label = "Observation" if style == "style2" else "Test results"
        assert make_chat("react", style, "full_history", 1)[-1]["content"].startswith(f"{label}:")
        assert f"{label} for Latest Code:" in make_chat("react", style, "latest", 1)[-1]["content"]
        assert f"{label} for Previous Code 1:" in make_chat("react", style, "flat_history", 1)[-1]["content"]


def test_only_full_history_has_assistant_turns():
    for mode in HISTORY_MODES:
        roles = {message["role"] for message in make_chat("reflection", "base", mode, 2)}
        assert ("assistant" in roles) == (mode == "full_history")


def test_latest_equals_flat_history_when_there_is_one_attempt():
    latest = make_chat("react", "style1", "latest", 1)
    flat = make_chat("react", "style1", "flat_history", 1)
    assert flat[1]["content"].replace("Previous Code 1", "Latest Code") == latest[1]["content"]


def test_sample_prompt_printout_covers_all_methods_and_levels():
    for mode in HISTORY_MODES:
        text = render_sample_prompts("base", mode, previous_attempts=2)
        for expected in ("ROUND 0", "SELF-REFLECTION", "'pass_fail'", "'traceback'", "'expected_vs_actual'", mode):
            assert expected in text
