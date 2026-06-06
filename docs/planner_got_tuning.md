# Planner GoT Tuning Notes

This project uses planner-side Graph-of-Thoughts search to help the planner keep a small set of explicit hypotheses and react to executor evidence. The code now centralizes Planner GoT defaults and heuristic weights in `nyuctf_multiagent/planner_got_tuning.py`.

This file explains which values are literature-inspired and which are engineering choices for this CTF system.

## Primary references

1. Graph of Thoughts: Solving Elaborate Problems with Large Language Models
   https://arxiv.org/abs/2308.09687
2. Tree of Thoughts: Deliberate Problem Solving with Large Language Models
   https://arxiv.org/abs/2305.10601
3. ReAct: Synergizing Reasoning and Acting in Language Models
   https://arxiv.org/abs/2210.03629
4. Uncertainty of Thoughts: Uncertainty-Aware Planning Enhances Information Seeking in Large Language Models
   https://arxiv.org/abs/2402.03271
5. Beam Search: Faster and Monotonic
   https://arxiv.org/abs/2204.02929

## What the literature supports directly

- Multiple candidate reasoning branches are useful.
  GoT and ToT both motivate exploring more than one reasoning path instead of committing to a single chain too early.

- The search should stay bounded.
  ToT-style search improves reasoning, but every extra branch costs tokens and downstream actions. Beam-search literature makes the same tradeoff explicit: increasing beam width can improve solution quality, but width is a cost knob and should stay small unless there is evidence that more breadth pays off.

- External evidence should shape planning.
  ReAct and UoT both support the idea that reasoning quality improves when plans are updated using interaction results rather than only internal self-talk.

- Confidence should affect control flow.
  UoT motivates using uncertainty or confidence signals to decide when to seek more information, regenerate branches, or avoid overcommitting to weak lines of attack.

## What is still an engineering choice here

The exact numeric values in this project are not taken verbatim from any paper. The papers motivate the structure of the policy, while the numbers are tuned for a budgeted CTF loop with an expensive executor. In other words: literature supports the direction, but these thresholds are system defaults, not canonical constants.

## Justification by constant group

### Search breadth and budget defaults

- `max_candidates=3`
  Small bounded branching keeps planner generations diverse without exploding executor fan-out. This is the practical "small beam" setting.

- `keep_best=2`
  Preserves a primary branch and one credible alternative. This is enough to avoid brittle single-path commitment while keeping prompts compact.

- `max_active_thoughts=4`
  Lets the graph remember more than the immediate shortlist, but still keeps ranking and planner prompts readable.

- `generation_max_tokens=900`
  Large enough for structured JSON with several candidates and rationales, but small enough to stop planner-side branch generation from dominating the total token budget.

- `regenerate_every_n_rounds=3`
  Forces periodic reconsideration, but not every round. This reflects the ReAct idea that action feedback matters and the beam-search idea that replanning has a real computational cost.

- `max_generations=8`
  Keeps planner-side exploration bounded over the lifetime of a challenge run.

- `min_remaining_budget_ratio=0.2`
  Reserves roughly the last 20% of budget for executor follow-through and flag submission rather than spending it all on new planner branches.

### Confidence and checkpoint defaults

- `initial_confidence_cutoff=0.6`
  Slightly above neutral, so branches need modest support before they are treated as healthy. This is conservative without requiring near-certainty.

- `checkpoint_interval_rounds=3`
  Frequent enough to catch failing branches early, but not so frequent that checkpoint bookkeeping overwhelms executor progress.

- `early_abort_confidence=0.25`
  This is intentionally low: the system only aborts aggressively when confidence is substantially below neutral and evidence is poor.

- Adaptive threshold values:
  `period=5`, `floor=0.3`, `ceiling=0.8`, `offset=0.1`
  These values keep adaptation slow and bounded. The cutoff can move with observed evidence quality, but it cannot collapse into overconfidence or become so strict that nearly every branch is discarded.

### Candidate scoring weights

These weights encode a simple policy:

- actionable tasks matter more than verbose wording
- expected evidence is rewarded because it improves falsifiability
- diversity is rewarded by penalizing large task overlap with active branches

Specifically:

- `task_presence_bonus=1.0`
  A branch without a concrete task should rank poorly.

- `long_task_bonus=0.25` after `40` chars
  Slight reward for specificity, but only slight, since longer text is not inherently better.

- `expected_evidence_bonus=0.5`
  Strong reward because testable hypotheses are easier to validate or kill quickly.

- `long_hypothesis_bonus=0.25` after `20` chars
  Small reward for non-trivial hypotheses, but weaker than the task bonus.

- `task_overlap_penalty=0.75`
  Large enough to discourage near-duplicate branches, which is the main failure mode of naive multi-branch prompting.

### Evidence update weights

These values make evidence matter more than prior confidence:

- `supported=+1.5`
- `mixed=+0.25`
- `contradicted=-1.5`
- `per_finding_bonus=+0.2` up to `3` findings
- `next_steps_bonus=+0.3`
- `candidate_flag_bonus=+2.0`

The pattern is deliberate: support and contradiction should move a branch materially, while extra findings and next steps only provide smaller adjustments.

### Branch probability adjustments

- `supported_branch_boost=+0.2`
- `contradicted_branch_penalty=-0.3`

Contradiction is penalized more strongly than support is rewarded because false positives in CTF planning are costly; a bad branch can waste many executor rounds.

### Flag outcome adjustments

- `solved_flag_bonus=+5.0`
- `rejected_flag_penalty=-6.0`
- `rejected_flag_confidence_cap=0.2`

Rejected flags should sharply reduce trust in the branch, because a failed submission is strong external evidence. The penalty is slightly larger in magnitude than the success bonus so the system is cautious about reusing a disproven path.

## Practical interpretation

If you want to retune Planner GoT:

- change search breadth defaults when you want more or less planner exploration
- change heuristic weights when you want a different branch-ranking policy
- change confidence thresholds when you want more or less aggressive regeneration

The important part is that these values now live in one place and are documented as system choices instead of unexplained numbers.
