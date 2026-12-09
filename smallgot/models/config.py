"""Model hyperparameters for S1 (direct planner) and S3 (Small-GoT).

Fairness rules (proposal C2 + team plan):
* S1 and S3 use the same encoder architecture (EncoderConfig sizes). Learning rate
  and dropout were searched for both models with the same grid and budget on the
  validation split; S1 uses its winner, S3 keeps the defaults (see TrainConfig).
* The proposal compares Small-GoT with "a direct planner of the same size".
  S3 has nine heads and S1 has one, so S1's trajectory head is widened until
  the total parameter counts differ by at most PARAM_MATCH_TOLERANCE
  (see `match_s1_to_param_count`). Both counts are reported in the results.

Sizing rationale: V2V-GoT-QA has 12,290 official training samples (10,612 after
holding out the validation scenarios), so the default encoder stays around 0.45M
parameters (453k).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from smallgot.models.encoder import EncoderConfig

# Encoder size grid (searched once early on; the winner is shared by S1 and S3).
ENCODER_SWEEP: dict[str, tuple[int, ...]] = {
    "d_model": (64, 128, 256),
    "num_layers": (2, 3, 4),
}

# Max relative difference in total trainable parameters between S1 and S3.
PARAM_MATCH_TOLERANCE = 0.10

GOT_NODES = ("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9")

# Reasoning graphs (V2V-GoT Fig. 4). "full" = S3; "simplified_prediction" = S5 (Fig. 4c: Q6 and
# Q7 are skipped and Q8 reads Q5's answer; test-time only, on the S3 weights, as in the paper);
# "simplified_perception" = S4 (Fig. 4b: Q1-Q3 are skipped and Q4 answers without context; a
# separately trained model, see SmallGoT).
GRAPHS = ("full", "simplified_prediction", "simplified_perception")

# S4's extra training loss: the Q4 head answering without the Q1/Q3 context (the paper's
# additional "Q4 without context" training samples). Weighted like Q4 (see S3Config.loss_weights).
Q4_NO_CONTEXT = "q4_no_context"


@dataclass
class HeadConfig:
    """An MLP head: `num_layers` hidden layers of width `hidden`, then a linear output."""

    hidden: int = 256
    num_layers: int = 1


@dataclass
class S1Config:
    """S1: shared encoder + one Q9 trajectory head, trained on Q9 only."""

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    q9_head: HeadConfig = field(default_factory=HeadConfig)
    # Supplementary experiment (off in the main runs): Q9 = constant-velocity extrapolation of
    # the asker (S0) + the head's output. Same switch as S3Config.q9_cv_residual.
    q9_cv_residual: bool = False


@dataclass
class S3Config:
    """S3: shared encoder + nine GoT heads wired as in V2V-GoT Fig. 4a.

    Node losses: BCE for yes/no answers, cross-entropy for classes, and mean L2
    in meters for trajectories (the same form as S1's Q9 loss and the metric).
    `loss_weights` scale each node's loss; start equal, tune on validation.
    """

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    head: HeadConfig = field(default_factory=lambda: HeadConfig(hidden=128, num_layers=1))
    # (S4's extra Q4_NO_CONTEXT loss takes the "q4" weight unless it has its own entry.)
    loss_weights: dict[str, float] = field(default_factory=lambda: {n: 1.0 for n in GOT_NODES})
    # Train with ground-truth parent answers as context, test with model outputs (paper setting).
    # Parent answers are always passed as discrete values (0/1 flags, one-hots, positions).
    teacher_forcing: bool = True
    obj_threshold: float = 0.5  # probability above which a detection counts as selected
    # How Q1-Q5/Q7 object answers are passed to child heads:
    #   "objects"    (default, as in the paper): at most 3 distinct objects, one detection each --
    #                training flags the detection nearest each ground-truth answer object,
    #                testing flags the de-duplicated top-3 selection (same as the exported answer);
    #   "detections" (ablation): every detection within 2 m of an answer object in training
    #                (the per-detection labels, duplicates included), every detection above
    #                obj_threshold in testing.
    context_mode: str = "objects"
    # Plan fallbacks: replace the learned merge nodes with fixed rules.
    q4_rule_merge: bool = False  # Q4 = Q1 OR Q3
    q7_rule_merge: bool = False  # Q7 = Q5, except the detection at the other CAV takes Q6's answer
    cav_match_radius: float = 3.0  # metres; detection-to-CAV match used by the Q7 rule
    # Q8 reads own_plan through its own embedding instead of the one shared by Q1/Q3/Q4/Q5/Q7,
    # whose gradients come mostly from the large Q5/Q7 losses. False = runs before 2026-12-06.
    q8_own_plan_embed: bool = True
    # Supplementary experiments (both off in the main runs, which follow the paper):
    # * q9_cv_residual: Q9 = constant-velocity extrapolation of the asker (S0) + the head's output.
    #   No new information: the extrapolation uses the asker's t-1 and t positions (encoder inputs).
    # * own_plan_source: "true" (paper: the question texts carry the asker's planned trajectory,
    #   which in this data equals its true future) or "constant_velocity" (the heads that read
    #   own_plan get the constant-velocity extrapolation instead, in training and testing, so S3
    #   has exactly the information S1 has).
    q9_cv_residual: bool = False
    own_plan_source: str = "true"
    # Which reasoning graph forward() runs (see GRAPHS). Every graph builds the same modules, so
    # S3 checkpoints load unchanged into a "simplified_prediction" model, and S4 checkpoints into
    # a "full" one. "simplified_perception" also changes training (the extra Q4_NO_CONTEXT loss).
    graph: str = "full"


def matched_s1_config(s3: S3Config | None = None, head_layers: int = 2) -> S1Config:
    """S1 config with S3's encoder and a Q9 head sized so S1 matches S3's parameter count.

    Use this (not the plain S1Config default) for the reported S1 vs S3 runs.
    With the defaults: S3 ~844k params -> S1 head of 2 x 558 hidden units (~844k).
    """
    from smallgot.models import count_parameters  # local import avoids a cycle
    from smallgot.models.small_got import SmallGoT

    s3 = s3 or S3Config()
    base = S1Config(encoder=s3.encoder, q9_head=HeadConfig(num_layers=head_layers),
                    q9_cv_residual=s3.q9_cv_residual)
    return match_s1_to_param_count(count_parameters(SmallGoT(s3)), base)


def match_s1_to_param_count(
    target: int,
    base: S1Config | None = None,
    tolerance: float = PARAM_MATCH_TOLERANCE,
    max_hidden: int = 8192,
) -> S1Config:
    """Return a copy of `base` whose Q9 head width makes S1 have ~`target` parameters.

    Only the head width changes; the encoder is left untouched. Raises
    ValueError if no width gets within `tolerance` of `target`.
    """
    from smallgot.models import count_parameters  # local import avoids a cycle
    from smallgot.models.direct_planner import DirectPlanner

    base = base or S1Config()

    def size(hidden: int) -> int:
        cfg = replace(base, q9_head=replace(base.q9_head, hidden=hidden))
        return count_parameters(DirectPlanner(cfg))

    lo, hi = 1, max_hidden
    while lo < hi:  # smallest width whose size >= target
        mid = (lo + hi) // 2
        if size(mid) < target:
            lo = mid + 1
        else:
            hi = mid
    best = min((max(lo - 1, 1), lo), key=lambda h: abs(size(h) - target))

    got = size(best)
    if abs(got - target) > tolerance * target:
        raise ValueError(
            f"cannot match {target} params within {tolerance:.0%}: best width {best} gives {got}"
        )
    return replace(base, q9_head=replace(base.q9_head, hidden=best))
