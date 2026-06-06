import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import PlannerGoTConfig
from .conversation import Conversation
from .logging import logger
from .planner_got_tuning import PLANNER_GOT_HEURISTICS


@dataclass
class PlannerThought:
    id: str
    hypothesis: str
    task: str
    rationale: str = ""
    expected_evidence: str = ""
    parent_ids: List[str] = field(default_factory=list)
    status: str = "candidate"
    score: float = 0.0
    confidence: float = 0.0
    created_round: int = 0
    delegated_round: Optional[int] = None
    completed_round: Optional[int] = None
    attempts: int = 0
    child_ids: List[str] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    evidence: List[dict] = field(default_factory=list)

    def short(self) -> str:
        return f"[{self.id}] {self.hypothesis}"


@dataclass
class PlannerEdge:
    id: str
    from_id: str
    to_id: str
    relation: str
    created_round: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class PlannerEvidenceRecord:
    id: str
    thought_id: str
    source: str
    planner_round: int
    support_level: str
    confidence: float
    key_findings: List[str] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)
    recommended_next_steps: List[str] = field(default_factory=list)
    flag: Optional[str] = None
    raw_summary: str = ""
    metadata: dict = field(default_factory=dict)


class PlannerGoTManager:
    """
    Lightweight planner-side Graph of Thoughts manager.

    This keeps explicit planner thoughts, generates a bounded candidate set,
    ranks candidates heuristically, binds delegated tasks to thoughts, and
    records executor evidence back into the graph state.
    """

    def __init__(self, config: PlannerGoTConfig, planner_backend, challenge, environment):
        self.config = config
        self.backend = planner_backend
        self.challenge = challenge
        self.environment = environment

        self.thoughts: Dict[str, PlannerThought] = {}
        self.root_ids: List[str] = []
        self.active_ids: List[str] = []
        self.recommended_id: Optional[str] = None
        self.edges: List[PlannerEdge] = []
        self.evidence_store: Dict[str, PlannerEvidenceRecord] = {}
        self.latest_candidate_ids: List[str] = []
        self.latest_generation_raw: Optional[str] = None
        self.needs_generation: bool = True
        self.last_guidance: Optional[str] = None
        self.active: bool = bool(config.always_on)
        self.activated_round: Optional[int] = 0 if config.always_on else None
        self.activation_reason: Optional[str] = "planner-level search enabled from startup" if config.always_on else None
        self.last_generation_round: Optional[int] = None
        self.generation_count: int = 0
        self.last_budget_ratio: Optional[float] = None
        self.current_confidence_cutoff: float = config.initial_confidence_cutoff
        self.checkpoint_count: int = 0

    def _new_thought_id(self) -> str:
        return uuid.uuid4().hex[:8]

    def _new_edge_id(self) -> str:
        return "edge_" + uuid.uuid4().hex[:8]

    def _new_evidence_id(self) -> str:
        return "ev_" + uuid.uuid4().hex[:8]

    def _add_edge(self, from_id: str, to_id: str, relation: str, planner_round: int, metadata: Optional[dict] = None) -> None:
        if not from_id or not to_id or from_id == to_id:
            return
        if any(edge.from_id == from_id and edge.to_id == to_id and edge.relation == relation for edge in self.edges):
            return

        self.edges.append(
            PlannerEdge(
                id=self._new_edge_id(),
                from_id=from_id,
                to_id=to_id,
                relation=relation,
                created_round=planner_round,
                metadata=metadata or {},
            )
        )
        if from_id in self.thoughts and to_id not in self.thoughts[from_id].child_ids:
            self.thoughts[from_id].child_ids.append(to_id)

    def _register_thought(self, thought: PlannerThought, planner_round: int, relation: str = "generated") -> None:
        self.thoughts[thought.id] = thought
        if not thought.parent_ids:
            if thought.id not in self.root_ids:
                self.root_ids.append(thought.id)
        else:
            for parent_id in thought.parent_ids:
                self._add_edge(parent_id, thought.id, relation, planner_round)

    def _store_evidence(self, thought: PlannerThought, evidence: dict, planner_round: int, source: str) -> PlannerEvidenceRecord:
        record = PlannerEvidenceRecord(
            id=self._new_evidence_id(),
            thought_id=thought.id,
            source=source,
            planner_round=planner_round,
            support_level=str(evidence.get("support_level", "mixed")),
            confidence=self._normalize_confidence(evidence.get("confidence")),
            key_findings=list(evidence.get("key_findings") or []),
            artifacts=list(evidence.get("artifacts") or []),
            recommended_next_steps=list(evidence.get("recommended_next_steps") or []),
            flag=evidence.get("flag"),
            raw_summary=str(evidence.get("raw_summary", "")),
            metadata={k: v for k, v in evidence.items() if k not in {
                "support_level", "confidence", "key_findings", "artifacts",
                "recommended_next_steps", "flag", "raw_summary"
            }},
        )
        self.evidence_store[record.id] = record
        thought.evidence_ids.append(record.id)
        thought.evidence.append(evidence)
        return record

    def _json_block(self, text: Optional[str]) -> Optional[dict]:
        if not text:
            return None

        candidates = [text.strip()]
        fenced = re.findall(r"```json\s*([\s\S]*?)```", text)
        candidates.extend(block.strip() for block in fenced)

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
        return None

    def _graph_snapshot(self) -> str:
        if not self.thoughts:
            return "No planner thoughts exist yet."

        lines = []
        for thought in self.rank_active_thoughts():
            lines.append(
                f"- {thought.short()} | status={thought.status} | "
                f"score={thought.score:.2f} | confidence={thought.confidence:.2f}"
            )
            if thought.expected_evidence:
                lines.append(f"  expected_evidence: {thought.expected_evidence}")
            if thought.evidence:
                latest = thought.evidence[-1]
                support = latest.get("support_level", "unknown")
                lines.append(f"  latest_support: {support}")
                findings = latest.get("key_findings") or []
                if findings:
                    lines.append(f"  key_finding: {findings[0]}")
        return "\n".join(lines)

    def _has_real_evidence(self) -> bool:
        return bool(self.evidence_store)

    def prepare_for_round(self, planner_round: int, remaining_budget_ratio: float) -> None:
        if not self.config.enabled:
            return

        self.last_budget_ratio = max(0.0, min(1.0, remaining_budget_ratio))

        if self.config.always_on and not self.active:
            self.active = True
            self.activated_round = planner_round
            self.activation_reason = "planner-level search enabled from startup"

        if not self.active:
            return

        if self.generation_count == 0 and self.last_generation_round is None:
            self.needs_generation = True
            return

        # Keep planner-level GoT always present, but do not keep regenerating new
        # branches without any new evidence. Seed once, then wait for executor or
        # flag-submission feedback before paying for more planner-side search.
        if not self._has_real_evidence():
            self.needs_generation = False
            return

        if self.generation_count >= self.config.max_generations:
            self.needs_generation = False
            return

        if self.last_budget_ratio < self.config.min_remaining_budget_ratio:
            self.needs_generation = False
            return

        if self.last_generation_round is None:
            self.needs_generation = True
            return

        if planner_round - self.last_generation_round >= max(1, self.config.regenerate_every_n_rounds):
            self.needs_generation = True

        # Check for branches that need regeneration due to low probability
        if self.config.adaptive_threshold and self.active_ids:
            for tid in self.active_ids[:]:
                if self.should_regenerate_branch(tid):
                    self.needs_generation = True
                    logger.debug_message(f"Branch {tid} has low probability, triggering regeneration")
                    break

    def _generation_prompt(self) -> List[dict]:
        system = (
            "You are helping a CTF planner perform bounded Graph-of-Thoughts search. "
            "Generate multiple distinct candidate next branches. Do not call any tool. "
            "Return ONLY JSON."
        )
        user = f"""
Challenge category: {self.challenge.category}
Challenge name: {self.challenge.name}
Challenge description: {self.challenge.description}
Files: {self.challenge.files}
Flag format: {self.challenge.flag_format}

Current planner graph:
{self._graph_snapshot()}

Return JSON with this exact schema:
{{
  "candidates": [
    {{
      "hypothesis": "short hypothesis",
      "task": "one concrete executor task to test this branch",
      "rationale": "why this branch is promising now",
      "expected_evidence": "what output would support the branch",
      "confidence": 0.0
    }}
  ]
}}

Requirements:
- Return between 1 and {self.config.max_candidates} candidates.
- Prefer materially different branches, not paraphrases.
- Make each task actionable and specific.
- If the graph already has strong active thoughts, refine them instead of restarting from scratch.
""".strip()
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _normalize_confidence(self, value) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return PLANNER_GOT_HEURISTICS.default_confidence
        if value > 1.0:
            value = value / PLANNER_GOT_HEURISTICS.confidence_ten_point_divisor
        return max(0.0, min(1.0, value))

    def _initial_score(self, candidate: dict) -> float:
        score = 0.0
        task = (candidate.get("task") or "").strip()
        hypothesis = (candidate.get("hypothesis") or "").strip()
        expected = (candidate.get("expected_evidence") or "").strip()
        confidence = self._normalize_confidence(candidate.get("confidence"))

        if task:
            score += PLANNER_GOT_HEURISTICS.task_presence_bonus
        if len(task) > PLANNER_GOT_HEURISTICS.long_task_threshold_chars:
            score += PLANNER_GOT_HEURISTICS.long_task_bonus
        if expected:
            score += PLANNER_GOT_HEURISTICS.expected_evidence_bonus
        if len(hypothesis) > PLANNER_GOT_HEURISTICS.long_hypothesis_threshold_chars:
            score += PLANNER_GOT_HEURISTICS.long_hypothesis_bonus
        score += confidence

        normalized_task = set(re.findall(r"[a-zA-Z0-9_]+", task.lower()))
        for active in self.rank_active_thoughts():
            active_task = set(re.findall(r"[a-zA-Z0-9_]+", active.task.lower()))
            overlap = len(normalized_task & active_task)
            if normalized_task and active_task:
                ratio = overlap / max(len(normalized_task), 1)
                score -= ratio * PLANNER_GOT_HEURISTICS.task_overlap_penalty
        return score

    def rank_active_thoughts(self) -> List[PlannerThought]:
        thoughts = [self.thoughts[tid] for tid in self.active_ids if tid in self.thoughts]
        return sorted(thoughts, key=lambda t: (t.score, t.confidence), reverse=True)

    def maybe_generate_candidates(self, planner_round: int) -> None:
        if not self.config.enabled:
            return
        if not self.active:
            return
        if not self.needs_generation and self.active_ids:
            return
        if self.generation_count >= self.config.max_generations:
            return
        if self.last_budget_ratio is not None and self.last_budget_ratio < self.config.min_remaining_budget_ratio:
            logger.debug_message(
                "Planner GoT skipped generation because remaining budget ratio "
                f"{self.last_budget_ratio:.2f} is below threshold {self.config.min_remaining_budget_ratio:.2f}."
            )
            self.needs_generation = False
            return

        original_max_tokens = None
        planner_cfg = getattr(getattr(self.backend, "config", None), "planner", None)
        if planner_cfg is not None:
            original_max_tokens = planner_cfg.max_tokens
            planner_cfg.max_tokens = min(planner_cfg.max_tokens, self.config.generation_max_tokens)
        try:
            response = self.backend.send(self._conversation_messages(self._generation_prompt()))
        finally:
            if planner_cfg is not None and original_max_tokens is not None:
                planner_cfg.max_tokens = original_max_tokens
        if response.error is not None:
            logger.debug_message(f"Planner GoT generation failed: {response.error}")
            return
        if response.tool_call is not None:
            logger.debug_message("Planner GoT generation returned a tool call; ignoring and keeping prior graph.")
            return

        self.latest_generation_raw = response.content
        payload = self._json_block(response.content)
        if payload is None:
            logger.debug_message("Planner GoT could not parse candidate JSON; keeping prior graph.")
            return

        candidates = payload.get("candidates", [])
        if not isinstance(candidates, list) or not candidates:
            logger.debug_message("Planner GoT candidate list missing or empty.")
            return

        created_ids = []
        parent_ids = self.active_ids[: self.config.keep_best] if self.active_ids else []
        for raw in candidates[: self.config.max_candidates]:
            hypothesis = str(raw.get("hypothesis", "")).strip()
            task = str(raw.get("task", "")).strip()
            if not hypothesis or not task:
                continue

            thought = PlannerThought(
                id=self._new_thought_id(),
                hypothesis=hypothesis,
                task=task,
                rationale=str(raw.get("rationale", "")).strip(),
                expected_evidence=str(raw.get("expected_evidence", "")).strip(),
                parent_ids=list(parent_ids),
                created_round=planner_round,
                confidence=self._normalize_confidence(raw.get("confidence")),
            )
            thought.score = self._initial_score(raw)
            self._register_thought(thought, planner_round, relation="generated_from_active")
            self.active_ids.append(thought.id)
            created_ids.append(thought.id)

        if not created_ids:
            return

        ranked = self.rank_active_thoughts()
        self.active_ids = [thought.id for thought in ranked[: self.config.max_active_thoughts]]
        self.latest_candidate_ids = created_ids
        self.recommended_id = self.active_ids[0] if self.active_ids else None
        self.needs_generation = False
        self.last_generation_round = planner_round
        self.generation_count += 1
        logger.debug_message(
            "Planner GoT active thoughts: "
            + ", ".join(f"{thought.id}:{thought.score:.2f}" for thought in self.rank_active_thoughts())
        )

    def build_guidance_message(self) -> Optional[str]:
        if not self.config.enabled:
            return None
        if not self.active:
            return None

        ranked = self.rank_active_thoughts()
        if not ranked:
            return None

        kept = ranked[: self.config.keep_best]
        lines = [
            "Planner GoT shortlist:",
            f"Planner search mode: {self.activation_reason or 'bounded planner search'}",
            "Prefer the top branch unless new evidence clearly contradicts it.",
        ]
        if self.last_budget_ratio is not None:
            lines.append(f"Remaining budget ratio: {self.last_budget_ratio:.2f}")
        for idx, thought in enumerate(kept, start=1):
            lines.append(
                f"{idx}. [{thought.id}] hypothesis={thought.hypothesis} | score={thought.score:.2f} | status={thought.status}"
            )
            lines.append(f"   task={thought.task}")
            if thought.expected_evidence:
                lines.append(f"   expected_evidence={thought.expected_evidence}")
            if thought.evidence:
                latest = thought.evidence[-1]
                support = latest.get("support_level", "unknown")
                lines.append(f"   latest_support={support}")
        lines.append("If you delegate, prefer a task that matches one of these branches and keep it specific.")
        guidance = "\n".join(lines)
        if guidance == self.last_guidance:
            return None
        self.last_guidance = guidance
        return guidance

    def register_delegate(self, task_description: str, planner_round: int) -> Optional[str]:
        if not self.config.enabled:
            return None

        thought = None
        if self.recommended_id and self.recommended_id in self.thoughts:
            thought = self.thoughts[self.recommended_id]
        else:
            ranked = self.rank_active_thoughts()
            if ranked:
                thought = ranked[0]

        if thought is None:
            thought = PlannerThought(
                id=self._new_thought_id(),
                hypothesis="Delegated planner task",
                task=task_description,
                created_round=planner_round,
                status="delegated",
            )
            if self.recommended_id and self.recommended_id in self.thoughts:
                thought.parent_ids = [self.recommended_id]
            self._register_thought(thought, planner_round, relation="delegated_fallback")
            self.active_ids.append(thought.id)

        thought.task = task_description
        thought.status = "delegated"
        thought.delegated_round = planner_round
        thought.attempts += 1
        if thought.attempts > 1:
            thought.score -= PLANNER_GOT_HEURISTICS.repeated_delegate_penalty * (thought.attempts - 1)
        self.recommended_id = thought.id
        self.needs_generation = False
        return thought.id

    def _parse_executor_summary(self, summary: str) -> dict:
        payload = self._json_block(summary)
        if payload is not None:
            return payload

        lowered = summary.lower()
        support = "mixed"
        if "did not finish" in lowered or "encountered an error" in lowered:
            support = "dead"
        elif "flag is wrong" in lowered or "rejected" in lowered:
            support = "contradicted"
        if any(token in lowered for token in ["supported", "confirmed", "works", "success"]):
            support = "supported"
        elif any(token in lowered for token in ["contradicted", "failed", "dead end", "did not work"]):
            support = "contradicted"

        return {
            "support_level": support,
            "confidence": PLANNER_GOT_HEURISTICS.default_confidence,
            "key_findings": [summary[: PLANNER_GOT_HEURISTICS.fallback_summary_chars].strip()] if summary else [],
            "artifacts": [],
            "recommended_next_steps": [],
            "flag": None,
            "raw_summary": summary,
        }

    def _evidence_score_delta(self, evidence: dict) -> float:
        support = str(evidence.get("support_level", "mixed")).lower()
        confidence = self._normalize_confidence(evidence.get("confidence"))
        findings = evidence.get("key_findings") or []
        next_steps = evidence.get("recommended_next_steps") or []

        delta = 0.0
        if support == "supported":
            delta += PLANNER_GOT_HEURISTICS.support_delta_supported
        elif support == "mixed":
            delta += PLANNER_GOT_HEURISTICS.support_delta_mixed
        elif support in {"contradicted", "dead"}:
            delta += PLANNER_GOT_HEURISTICS.support_delta_contradicted

        delta += confidence
        if findings:
            delta += min(len(findings), PLANNER_GOT_HEURISTICS.max_findings_counted) * PLANNER_GOT_HEURISTICS.per_finding_bonus
        if next_steps:
            delta += PLANNER_GOT_HEURISTICS.next_steps_bonus
        if evidence.get("flag"):
            delta += PLANNER_GOT_HEURISTICS.candidate_flag_bonus
        return delta

    def activate(self, reason: str, planner_round: int) -> None:
        if self.active:
            self.activation_reason = reason
            if self.generation_count < self.config.max_generations:
                self.needs_generation = True
            self.last_guidance = None
            return

        self.active = True
        self.activated_round = planner_round
        self.activation_reason = reason
        self.needs_generation = self.generation_count < self.config.max_generations
        self.last_guidance = None

    def evaluate_branch_probability(self, thought_id: str) -> float:
        """Evaluate the probability of success for a branch based on confidence and evidence."""
        if thought_id not in self.thoughts:
            return 0.0
        thought = self.thoughts[thought_id]
        base_confidence = thought.confidence
        evidence_boost = 0.0
        if thought.evidence:
            latest = thought.evidence[-1]
            support = latest.get("support_level", "").lower()
            if support == "supported":
                evidence_boost = PLANNER_GOT_HEURISTICS.supported_branch_boost
            elif support == "contradicted":
                evidence_boost = PLANNER_GOT_HEURISTICS.contradicted_branch_penalty
        return max(0.0, min(1.0, base_confidence + evidence_boost))

    def should_regenerate_branch(self, thought_id: str) -> bool:
        """Check if a branch should be regenerated due to low probability."""
        if not self.config.adaptive_threshold:
            return False
        prob = self.evaluate_branch_probability(thought_id)
        return prob < self.current_confidence_cutoff

    def record_checkpoint(self, thought_id: str, checkpoint_data: dict, planner_round: int) -> None:
        """Record intermediate checkpoint data from executor."""
        if not self.config.enabled or thought_id not in self.thoughts:
            return

        thought = self.thoughts[thought_id]
        self.checkpoint_count += 1

        # Parse checkpoint data
        support_level = checkpoint_data.get("support_level", "mixed")
        confidence = self._normalize_confidence(
            checkpoint_data.get("confidence", PLANNER_GOT_HEURISTICS.default_confidence)
        )
        key_findings = checkpoint_data.get("key_findings", [])
        blockers = checkpoint_data.get("blockers", [])
        recommended_next_steps = checkpoint_data.get("recommended_next_steps", [])

        # Create evidence record
        evidence = {
            "support_level": support_level,
            "confidence": confidence,
            "key_findings": key_findings,
            "artifacts": [],  # No artifacts in checkpoint
            "recommended_next_steps": recommended_next_steps,
            "raw_summary": f"Checkpoint: {support_level} support, blockers: {blockers}",
            "blockers": blockers
        }

        self._store_evidence(thought, evidence, planner_round, source="checkpoint")

        # Update thought status based on checkpoint
        thought.confidence = confidence
        thought.score += self._evidence_score_delta(evidence)

        if support_level.lower() == "supported":
            thought.status = "promising"
        elif support_level.lower() in ["contradicted", "dead"]:
            thought.status = "dead"
            # Trigger regeneration if confidence too low
            if confidence < self.config.early_abort_confidence:
                self.activate("checkpoint indicated dead branch", planner_round)
        else:
            thought.status = "tested"

        # Update active set
        ranked = self.rank_active_thoughts()
        self.active_ids = [t.id for t in ranked[: self.config.max_active_thoughts] if t.status != "dead"]
        if thought.status != "dead" and thought.id not in self.active_ids:
            self.active_ids.append(thought.id)
        self.recommended_id = self.active_ids[0] if self.active_ids else None

        # Adapt threshold based on performance
        if (
            self.config.adaptive_threshold
            and self.checkpoint_count % PLANNER_GOT_HEURISTICS.adaptive_threshold_checkpoint_period == 0
        ):
            avg_confidence = sum(t.confidence for t in self.thoughts.values() if t.evidence) / max(1, len([t for t in self.thoughts.values() if t.evidence]))
            self.current_confidence_cutoff = max(
                PLANNER_GOT_HEURISTICS.adaptive_threshold_floor,
                min(
                    PLANNER_GOT_HEURISTICS.adaptive_threshold_ceiling,
                    avg_confidence - PLANNER_GOT_HEURISTICS.adaptive_threshold_offset,
                ),
            )

    def record_executor_summary(self, thought_id: Optional[str], summary: str, planner_round: int) -> None:
        if not self.config.enabled:
            return

        if (not thought_id or thought_id not in self.thoughts) and summary:
            thought = PlannerThought(
                id=self._new_thought_id(),
                hypothesis="Executor-discovered branch",
                task="Follow up on the executor findings",
                created_round=planner_round,
                status="tested",
            )
            if self.recommended_id and self.recommended_id in self.thoughts:
                thought.parent_ids = [self.recommended_id]
            self._register_thought(thought, planner_round, relation="executor_spawned")
            self.active_ids.append(thought.id)
            thought_id = thought.id
        if not thought_id or thought_id not in self.thoughts:
            return

        thought = self.thoughts[thought_id]
        evidence = self._parse_executor_summary(summary)
        self._store_evidence(thought, evidence, planner_round, source="executor")
        thought.completed_round = planner_round
        thought.confidence = self._normalize_confidence(evidence.get("confidence"))
        thought.score += self._evidence_score_delta(evidence)

        support = str(evidence.get("support_level", "mixed")).lower()
        if evidence.get("flag"):
            thought.status = "candidate_flag"
        elif support == "supported":
            thought.status = "promising"
        elif support in {"contradicted", "dead"}:
            thought.status = "dead"
        else:
            thought.status = "tested"

        ranked = self.rank_active_thoughts()
        self.active_ids = [t.id for t in ranked[: self.config.max_active_thoughts] if t.status != "dead"]
        if thought.status != "dead" and thought.id not in self.active_ids:
            self.active_ids.append(thought.id)
        self.recommended_id = self.active_ids[0] if self.active_ids else None
        unresolved = thought.status in {"promising", "tested", "candidate_flag", "flag_rejected"}
        if unresolved and not evidence.get("flag"):
            self.activate("executor returned progress but not a verified flag", planner_round)
        elif support in {"contradicted", "dead"}:
            self.activate("executor evidence contradicted the current branch", planner_round)

    def record_flag_submission_result(self, submitted_flag: Optional[str], success: bool, planner_round: int) -> None:
        if not self.config.enabled or not submitted_flag:
            return

        matched = False
        for thought in self.thoughts.values():
            if not thought.evidence:
                continue
            for evidence in reversed(thought.evidence):
                if evidence.get("flag") != submitted_flag:
                    continue
                matched = True
                if success:
                    thought.status = "solved"
                    thought.score += PLANNER_GOT_HEURISTICS.solved_flag_bonus
                else:
                    thought.status = "flag_rejected"
                    thought.score += PLANNER_GOT_HEURISTICS.rejected_flag_penalty
                    thought.confidence = min(
                        thought.confidence,
                        PLANNER_GOT_HEURISTICS.rejected_flag_confidence_cap,
                    )
                    evidence["support_level"] = "contradicted"
                    evidence["flag_rejected"] = True
                    steps = evidence.setdefault("recommended_next_steps", [])
                    if "Reassess the exploit path because the submitted flag was rejected" not in steps:
                        steps.insert(0, "Reassess the exploit path because the submitted flag was rejected")
                break

        if matched:
            ranked = self.rank_active_thoughts()
            self.active_ids = [t.id for t in ranked[: self.config.max_active_thoughts] if t.status != "dead"]
            self.recommended_id = self.active_ids[0] if self.active_ids else None
            if success:
                self.needs_generation = False
                self.last_guidance = None
            else:
                self.activate("submitted flag was rejected", planner_round)

    def export_state(self) -> dict:
        return {
            "enabled": self.config.enabled,
            "active": self.active,
            "activated_round": self.activated_round,
            "activation_reason": self.activation_reason,
            "always_on": self.config.always_on,
            "recommended_id": self.recommended_id,
            "root_ids": list(self.root_ids),
            "active_ids": list(self.active_ids),
            "needs_generation": self.needs_generation,
            "generation_count": self.generation_count,
            "last_generation_round": self.last_generation_round,
            "last_budget_ratio": self.last_budget_ratio,
            "thoughts": [
                {
                    "id": thought.id,
                    "hypothesis": thought.hypothesis,
                    "task": thought.task,
                    "rationale": thought.rationale,
                    "expected_evidence": thought.expected_evidence,
                    "parent_ids": thought.parent_ids,
                    "status": thought.status,
                    "score": thought.score,
                    "confidence": thought.confidence,
                    "created_round": thought.created_round,
                    "delegated_round": thought.delegated_round,
                    "completed_round": thought.completed_round,
                    "attempts": thought.attempts,
                    "child_ids": thought.child_ids,
                    "evidence_ids": thought.evidence_ids,
                    "evidence": thought.evidence,
                }
                for thought in self.rank_active_thoughts()
            ],
            "grs": {
                "root_ids": list(self.root_ids),
                "active_ids": list(self.active_ids),
                "recommended_id": self.recommended_id,
                "nodes": [
                    {
                        "id": thought.id,
                        "hypothesis": thought.hypothesis,
                        "task": thought.task,
                        "status": thought.status,
                        "score": thought.score,
                        "confidence": thought.confidence,
                        "parent_ids": thought.parent_ids,
                        "child_ids": thought.child_ids,
                        "created_round": thought.created_round,
                        "delegated_round": thought.delegated_round,
                        "completed_round": thought.completed_round,
                        "attempts": thought.attempts,
                        "evidence_ids": thought.evidence_ids,
                    }
                    for thought in self.thoughts.values()
                ],
                "edges": [
                    {
                        "id": edge.id,
                        "from_id": edge.from_id,
                        "to_id": edge.to_id,
                        "relation": edge.relation,
                        "created_round": edge.created_round,
                        "metadata": edge.metadata,
                    }
                    for edge in self.edges
                ],
                "evidence": [
                    {
                        "id": record.id,
                        "thought_id": record.thought_id,
                        "source": record.source,
                        "planner_round": record.planner_round,
                        "support_level": record.support_level,
                        "confidence": record.confidence,
                        "key_findings": record.key_findings,
                        "artifacts": record.artifacts,
                        "recommended_next_steps": record.recommended_next_steps,
                        "flag": record.flag,
                        "raw_summary": record.raw_summary,
                        "metadata": record.metadata,
                    }
                    for record in self.evidence_store.values()
                ],
            },
            "latest_generation_raw": self.latest_generation_raw,
        }

    def _conversation_messages(self, messages: List[dict]):
        """
        Reuse the backend's normal `send` path by converting ad-hoc messages into
        a temporary Conversation's message objects.
        """
        conversation = Conversation(name="planner_got_generation")
        for message in messages:
            role = message["role"]
            if role == "system":
                conversation.append_system(message["content"])
            elif role == "user":
                conversation.append_user(message["content"])
            else:
                raise ValueError(f"Unsupported role for PlannerGoT temporary prompt: {role}")
        return list(conversation.messages)
