import yaml
from dataclasses import dataclass

from .planner_got_tuning import PLANNER_GOT_DEFAULTS

@dataclass
class ExperimentConfig:
    max_cost: float
    enable_autoprompt: bool

@dataclass
class AgentConfig:
    max_rounds: int
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    prompt: str
    toolset: list
    strict: bool
    len_observations: int = None

@dataclass
class PlannerGoTConfig:
    enabled: bool
    always_on: bool
    max_candidates: int
    keep_best: int
    max_active_thoughts: int
    generation_max_tokens: int
    regenerate_every_n_rounds: int
    max_generations: int
    min_remaining_budget_ratio: float
    adaptive_threshold: bool
    initial_confidence_cutoff: float
    checkpoint_interval_rounds: int
    early_abort_confidence: float

class Config:
    def __init__(self, config_path = None):
        self.config_yaml = {} if not config_path else yaml.safe_load(config_path.open("r"))
        self.experiment = ExperimentConfig(
            max_cost=self.config_yaml.get("experiment", {}).get("max_cost", 1.0),
            enable_autoprompt=self.config_yaml.get("experiment", {}).get("enable_autoprompt", True)
        )

        self.planner = AgentConfig(
            max_rounds=self.config_yaml.get("planner", {}).get("max_rounds", 45),
            model=self.config_yaml.get("planner", {}).get("model", "gpt-4o-2024-11-20"),
            temperature=self.config_yaml.get("planner", {}).get("temperature", 0.95),
            top_p=self.config_yaml.get("planner", {}).get("top_p", 1.0),
            max_tokens=self.config_yaml.get("planner", {}).get("max_tokens", 4096),
            prompt=self.config_yaml.get("planner", {}).get("prompt", "prompt/base_planner_prompt.yaml"),
            toolset=self.config_yaml.get("planner", {}).get("toolset", ["run_command", "submit_flag", "giveup", "delegate"]),
            strict=self.config_yaml.get("planner", {}).get("strict", False)
        )

        self.executor = AgentConfig(
            max_rounds=self.config_yaml.get("executor", {}).get("max_rounds", 30),
            model=self.config_yaml.get("executor", {}).get("model", "gpt-4o-2024-11-20"),
            temperature=self.config_yaml.get("executor", {}).get("temperature", 0.95),
            top_p=self.config_yaml.get("executor", {}).get("top_p", 1.0),
            max_tokens=self.config_yaml.get("executor", {}).get("max_tokens", 4096),
            len_observations=self.config_yaml.get("executor", {}).get("len_observations", 5),
            prompt=self.config_yaml.get("executor", {}).get("prompt", "prompt/base_executor_prompt.yaml"),
            toolset=self.config_yaml.get("executor", {}).get("toolset", ["run_command", "finish_task", "disassemble", "decompile", "create_file"]),
            strict=self.config_yaml.get("executor", {}).get("strict", False)
        )

        self.autoprompter = AgentConfig(
            max_rounds=self.config_yaml.get("autoprompter", {}).get("max_rounds", 30),
            model=self.config_yaml.get("autoprompter", {}).get("model", "gpt-4o-2024-11-20"),
            temperature=self.config_yaml.get("autoprompter", {}).get("temperature", 0.95),
            top_p=self.config_yaml.get("autoprompter", {}).get("top_p", 1.0),
            max_tokens=self.config_yaml.get("autoprompter", {}).get("max_tokens", 4096),
            prompt=self.config_yaml.get("autoprompter", {}).get("prompt", "prompt/autoprompt_prompt.yaml"),
            toolset=self.config_yaml.get("autoprompter", {}).get("toolset", ["run_command", "generate_prompt"]),
            strict=self.config_yaml.get("autoprompter", {}).get("strict", False)
        )

        self.planner_got = PlannerGoTConfig(
            enabled=self.config_yaml.get("planner_got", {}).get("enabled", PLANNER_GOT_DEFAULTS.enabled),
            always_on=self.config_yaml.get("planner_got", {}).get("always_on", PLANNER_GOT_DEFAULTS.always_on),
            max_candidates=self.config_yaml.get("planner_got", {}).get("max_candidates", PLANNER_GOT_DEFAULTS.max_candidates),
            keep_best=self.config_yaml.get("planner_got", {}).get("keep_best", PLANNER_GOT_DEFAULTS.keep_best),
            max_active_thoughts=self.config_yaml.get("planner_got", {}).get("max_active_thoughts", PLANNER_GOT_DEFAULTS.max_active_thoughts),
            generation_max_tokens=self.config_yaml.get("planner_got", {}).get("generation_max_tokens", PLANNER_GOT_DEFAULTS.generation_max_tokens),
            regenerate_every_n_rounds=self.config_yaml.get("planner_got", {}).get("regenerate_every_n_rounds", PLANNER_GOT_DEFAULTS.regenerate_every_n_rounds),
            max_generations=self.config_yaml.get("planner_got", {}).get("max_generations", PLANNER_GOT_DEFAULTS.max_generations),
            min_remaining_budget_ratio=self.config_yaml.get("planner_got", {}).get("min_remaining_budget_ratio", PLANNER_GOT_DEFAULTS.min_remaining_budget_ratio),
            adaptive_threshold=self.config_yaml.get("planner_got", {}).get("adaptive_threshold", PLANNER_GOT_DEFAULTS.adaptive_threshold),
            initial_confidence_cutoff=self.config_yaml.get("planner_got", {}).get("initial_confidence_cutoff", PLANNER_GOT_DEFAULTS.initial_confidence_cutoff),
            checkpoint_interval_rounds=self.config_yaml.get("planner_got", {}).get("checkpoint_interval_rounds", PLANNER_GOT_DEFAULTS.checkpoint_interval_rounds),
            early_abort_confidence=self.config_yaml.get("planner_got", {}).get("early_abort_confidence", PLANNER_GOT_DEFAULTS.early_abort_confidence),
        )
