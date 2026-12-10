from analyze_results import analysis_output_dir


def test_all_histories_outputs_are_grouped_by_history_mode():
    assert analysis_output_dir("analysis", "latest", True) == "analysis/latest"
    assert analysis_output_dir("analysis", "full_history", True) == "analysis/full_history"
    assert analysis_output_dir("analysis", "flat_history", True) == "analysis/flat_history"


def test_single_history_output_stays_in_output_directory():
    assert analysis_output_dir("analysis", "full_history", False) == "analysis"
