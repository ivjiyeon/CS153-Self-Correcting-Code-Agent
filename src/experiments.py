"""The experiment runners. Each one reads and writes result files, so they can run in any
order and an interrupted run continues where it stopped.

  run_single_shot  one greedy attempt per problem: starting point of every method
  run_iterative    self-reflection (no tests) or ReAct repair (visible-test feedback) for up to
                   max_rounds, with full conversation history; `use_all_tests=True` feeds back
                   visible AND hidden tests instead (an upper bound; hidden score no longer independent)
  run_best_of_n    bon_n independent samples per problem; the analysis evaluates any N <= bon_n"""
from collections import Counter
from typing import Dict, List, Optional

from src.code_cleaning import extract_code, sanitize_code, split_thought_and_code
from src.config import ExperimentConfig
from src.data_loading import CodingProblem
from src.feedback import compact_report, merge_reports
from src.language_model import LocalCodeModel
from src.prompts import build_chat, feedback_text_for_attempt, initial_messages
from src.records import ResultStore, chunks, make_record, results_name
from src.sandbox import evaluate_batch


def run_single_shot(model: LocalCodeModel, problems: List[CodingProblem], store: ResultStore,
                    config: ExperimentConfig, chunk_size: int = 64) -> None:
    """Greedy first attempt for every problem (single-shot is scored directly on these).

    Input:  model, problems, store (ResultStore), config, chunk_size (int) - problems per save.
    Output: None (writes single_shot records).
    """
    settings = {"temperature": 0.0, "max_new_tokens": config.max_new_tokens}
    finished = store.done_keys("single_shot")
    todo = [problem for problem in problems if (problem.task_id, 0, 0, None) not in finished]
    print(f"single-shot: {len(problems) - len(todo)} done, {len(todo)} to run", flush=True)
    for chunk in chunks(todo, chunk_size):
        prompts = [initial_messages(problem, config.prompt_style) for problem in chunk]
        generations = model.generate(prompts, n=1, temperature=0.0, desc="single-shot")
        parsed = [split_thought_and_code(generation[0].text) for generation in generations]
        codes = [sanitize_code(code) for _, code in parsed]
        evaluations = evaluate_batch(list(zip(codes, chunk)), config)
        store.append("single_shot", [
            make_record(config, "single_shot", problem, generation[0], code, evaluation, prompt_messages,
                        thought=thought, gen_settings=settings)
            for problem, generation, (thought, _), code, evaluation, prompt_messages
            in zip(chunk, generations, parsed, codes, evaluations, prompts)])


def attach_merged_feedback(record: dict, evaluation: Dict[str, dict], config: ExperimentConfig) -> None:
    """Store visible+hidden feedback on a record (use_all_tests only).

    Input:  record (dict) - modified in place, evaluation (dict) - hidden report with detail,
            config. Output: None.
    """
    merged_report = merge_reports(evaluation["visible"], evaluation["hidden"])
    record["feedback_report"] = compact_report(merged_report, keep_tests=config.max_feedback_tests + 2)
    record["feedback_all_pass"] = merged_report["all_pass"]


def has_passed_stop_rule(record: dict, use_all_tests: bool) -> bool:
    """Stop rule: all visible tests pass (all visible AND hidden for use_all_tests).

    Input:  record (dict), use_all_tests (bool). Output: bool.
    """
    return record["feedback_all_pass"] if use_all_tests else record["visible_all_pass"]


def run_iterative(model: LocalCodeModel, method: str, problems: List[CodingProblem], store: ResultStore,
                  config: ExperimentConfig, level: Optional[str] = None, use_all_tests: bool = False,
                  chunk_size: int = 64) -> None:
    """Self-reflection or ReAct repair for up to config.max_rounds rounds.

    Each round only problems whose last attempt still fails continue; active problems are
    generated together in batches, then tested in parallel; results are saved after every chunk.
    A problem that passes on its single-shot attempt gets no new records.

    Input:  model, method (str) - 'reflection' or 'react', problems, store, config,
            level (str) - feedback level for 'react', use_all_tests (bool) - feed back
            visible+hidden tests (name 'react_use_all_tests'), chunk_size (int).
    Output: None.
    """
    assert method in ("react", "reflection")
    assert not (use_all_tests and method != "react")
    if use_all_tests:
        level = config.use_all_tests_feedback_level
    assert (method == "react") == (level is not None), "ReAct needs a feedback level; reflection takes none."
    name = "react_use_all_tests" if use_all_tests else results_name(method, level)
    # "history" = how earlier attempts are shown to the model (older records say "full" = full_history)
    settings = {"temperature": 0.0, "max_new_tokens": config.max_new_tokens, "history": config.history_mode}

    single_shot_records = {record["task_id"]: record for record in store.load("single_shot")}
    missing = [problem.task_id for problem in problems if problem.task_id not in single_shot_records]
    assert not missing, f"Run single-shot first; missing {len(missing)} problems."
    by_id = {problem.task_id: problem for problem in problems}
    histories = {task_id: [single_shot_records[task_id]] for task_id in by_id}
    for record in sorted(store.load(name), key=lambda item: item["round"]):
        if record["task_id"] in histories:
            histories[record["task_id"]].append(record)

    if use_all_tests:      # single-shot records only hold hidden COUNTS; re-run with details to build feedback
        needs_feedback = [(task_id, record) for task_id, history in histories.items()
                          for record in history if "feedback_report" not in record]
        if needs_feedback:
            evaluations = evaluate_batch([(record["code"], by_id[task_id]) for task_id, record in needs_feedback],
                                         config, hidden_detail=True)
            for (_, record), evaluation in zip(needs_feedback, evaluations):
                attach_merged_feedback(record, evaluation, config)

    for round_index in range(1, config.max_rounds + 1):
        active = [task_id for task_id, history in histories.items()
                  if len(history) == round_index and not has_passed_stop_rule(history[-1], use_all_tests)]
        if not active:
            continue
        for chunk in chunks(active, chunk_size):
            chats = [build_chat(method, by_id[task_id], histories[task_id], level, config) for task_id in chunk]
            generations = model.generate(chats, n=1, temperature=0.0, desc=f"{name} round {round_index}")
            parsed = [split_thought_and_code(generation[0].text) for generation in generations]
            codes = [sanitize_code(code) for _, code in parsed]
            evaluations = evaluate_batch(list(zip(codes, [by_id[task_id] for task_id in chunk])), config,
                                         hidden_detail=use_all_tests)
            new_records = []
            for task_id, chat, generation, (thought, _), code, evaluation in zip(
                    chunk, chats, generations, parsed, codes, evaluations):
                # the feedback the model saw is computed from the previous attempt (histories is updated below)
                feedback_shown = (feedback_text_for_attempt(histories[task_id][-1], level, config)
                                  if method == "react" else None)
                record = make_record(config, method, by_id[task_id], generation[0], code, evaluation, chat,
                                     round_index=round_index, feedback_level=level, thought=thought,
                                     gen_settings=settings, uses_hidden_feedback=use_all_tests,
                                     feedback_shown=feedback_shown)
                if use_all_tests:
                    attach_merged_feedback(record, evaluation, config)
                new_records.append(record)
            store.append(name, new_records)
            for task_id, record in zip(chunk, new_records):
                histories[task_id].append(record)
        fixed_count = sum(has_passed_stop_rule(histories[task_id][-1], use_all_tests) for task_id in active)
        print(f"{name} round {round_index}: {len(active)} problems still failing before this round, "
              f"{fixed_count} now pass", flush=True)
    still_failing = sum(not has_passed_stop_rule(history[-1], use_all_tests) for history in histories.values())
    print(f"{name}: done. {still_failing} of {len(histories)} problems still fail.", flush=True)


def run_best_of_n(model: LocalCodeModel, problems: List[CodingProblem], store: ResultStore,
                  config: ExperimentConfig, chunk_size: int = 64) -> None:
    """Sample config.bon_n independent solutions per problem (no feedback, no revision).
    All samples are stored so the analysis can evaluate any N up to bon_n.

    Input:  model, problems, store, config, chunk_size (int). Output: None (writes best_of_n records).
    """
    settings = {"temperature": config.bon_temperature, "top_p": config.bon_top_p,
                "max_new_tokens": config.max_new_tokens}
    already_done = Counter(record["task_id"] for record in store.load("best_of_n"))
    todo = [problem for problem in problems if already_done[problem.task_id] < config.bon_n]
    print(f"best-of-N: {len(problems) - len(todo)} problems done, {len(todo)} to run (N = {config.bon_n})", flush=True)
    for chunk_index, chunk in enumerate(chunks(todo, chunk_size)):
        prompts_by_task = {problem.task_id: initial_messages(problem, config.prompt_style) for problem in chunk}
        generations = model.generate([prompts_by_task[problem.task_id] for problem in chunk],
                                     n=config.bon_n, temperature=config.bon_temperature, top_p=config.bon_top_p,
                                     seed=config.seed + 1000 + 100000 * store.shard_index + chunk_index,
                                     batch_size=config.bon_batch_size, desc="best-of-N")
        items = [(problem, sample_index, generation) for problem, problem_generations in zip(chunk, generations)
                 for sample_index, generation in enumerate(problem_generations)
                 if sample_index >= already_done[problem.task_id]]
        parsed = [split_thought_and_code(generation.text) for _, _, generation in items]
        codes = [sanitize_code(code) for _, code in parsed]
        evaluations = evaluate_batch([(code, problem) for code, (problem, _, _) in zip(codes, items)], config)
        store.append("best_of_n", [
            make_record(config, "best_of_n", problem, generation, code, evaluation,
                        prompts_by_task[problem.task_id], sample=sample_index,
                        thought=thought, gen_settings=settings)
            for (problem, sample_index, generation), (thought, _), code, evaluation
            in zip(items, parsed, codes, evaluations)])
