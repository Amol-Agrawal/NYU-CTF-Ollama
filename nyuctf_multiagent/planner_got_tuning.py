from dataclasses import dataclass


@dataclass(frozen=True)
class PlannerGoTDefaults:
    """
    Centralized defaults for planner-side Graph-of-Thoughts search.

    These defaults are intentionally conservative because planner-side search is
    expensive in this codebase: every additional branch can cause more executor
    work, more context growth, and more cost. See docs/planner_got_tuning.md for
    the rationale and literature references behind these settings.
    """

    enabled: bool = True
    always_on: bool = True
    max_candidates: int = 5
    keep_best: int = 2
    max_active_thoughts: int = 6
    generation_max_tokens: int = 1600
    regenerate_every_n_rounds: int = 3
    max_generations: int = 8
    min_remaining_budget_ratio: float = 0.2
    adaptive_threshold: bool = True
    initial_confidence_cutoff: float = 0.6
    checkpoint_interval_rounds: int = 3
    early_abort_confidence: float = 0.25


@dataclass(frozen=True)
class PlannerGoTHeuristics:
    """
    Heuristic weights used by PlannerGoTManager.

    These values are not claimed to be universal optima. They encode explicit
    design preferences that were previously hidden as magic numbers:
    actionable tasks over vague ones, bounded branch diversity, evidence-driven
    updates, and conservative confidence adaptation.
    """

    default_confidence: float = 0.5
    confidence_ten_point_divisor: float = 10.0

    long_task_threshold_chars: int = 40
    long_hypothesis_threshold_chars: int = 20

    task_presence_bonus: float = 1.0
    long_task_bonus: float = 0.25
    expected_evidence_bonus: float = 0.5
    long_hypothesis_bonus: float = 0.25
    task_overlap_penalty: float = 0.75

    repeated_delegate_penalty: float = 0.4
    fallback_summary_chars: int = 400

    support_delta_supported: float = 1.5
    support_delta_mixed: float = 0.25
    support_delta_contradicted: float = -1.5
    per_finding_bonus: float = 0.2
    max_findings_counted: int = 3
    next_steps_bonus: float = 0.3
    candidate_flag_bonus: float = 2.0

    supported_branch_boost: float = 0.2
    contradicted_branch_penalty: float = -0.3

    adaptive_threshold_checkpoint_period: int = 5
    adaptive_threshold_floor: float = 0.3
    adaptive_threshold_ceiling: float = 0.8
    adaptive_threshold_offset: float = 0.1

    solved_flag_bonus: float = 5.0
    rejected_flag_penalty: float = -6.0
    rejected_flag_confidence_cap: float = 0.2


PLANNER_GOT_DEFAULTS = PlannerGoTDefaults()
PLANNER_GOT_HEURISTICS = PlannerGoTHeuristics()
