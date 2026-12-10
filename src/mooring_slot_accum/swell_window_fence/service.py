"""Overflow-safe shifted-max ranking normalization and bounded swell drift fence."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import hashlib
import math
from typing import Iterable, Sequence

from mooring_slot_accum.bathymetry_scaler.contracts import ScaledStationFeature
from mooring_slot_accum.buoy_station_intake.contracts import NormalizedCandidate
from mooring_slot_accum.swell_window_fence.contracts import (
    DeploymentAction,
    DeploymentContext,
    DeploymentVerdict,
    FenceReport,
    FenceSlotStatus,
    NormalizedSlotWeight,
    SwellAdmission,
    SwellTelemetrySnapshot,
)
from mooring_slot_accum.vessel_rank_accum.contracts import RankScoreCard
from mooring_slot_accum.voyage_ver_db.contracts import VoyageRuleVersion

# Reviewable decision thresholds for the HOLD / TRIAL / PROCEED trade-off. These are
# class attributes so callers and audit tooling can read the exact constants used.
TRIAL_SWELL_FRACTION: float = 0.80
SCHEDULE_PRESSURE_THRESHOLD_DAYS: float = 1.0
TRIAL_ABORT_TURNAROUND_DAYS: float = 2.0
TRIAL_MAX_RISK: float = 0.85
DRIFT_PENALTY_STRENGTH: float = 0.5

_SWELL_REASON_PREFIX = "SWELL_EXCEEDS_"

# Compact status codes keep the per-candidate hot loop allocation-light. Index 0 = eligible.
_ELIGIBLE_CODE = 0
_QUARANTINED_SWELL_CODE = 1
_QUARANTINED_NON_FINITE_CODE = 2
_MASKED_CODE = 3
_STATUS_BY_CODE: tuple[FenceSlotStatus, ...] = (
    FenceSlotStatus.ELIGIBLE,
    FenceSlotStatus.QUARANTINED_SWELL,
    FenceSlotStatus.QUARANTINED_NON_FINITE,
    FenceSlotStatus.MASKED_EXCLUDED,
)
_CODE_BY_STATUS: dict[FenceSlotStatus, int] = {
    status: code for code, status in enumerate(_STATUS_BY_CODE)
}


def normalize_shifted_scores(scores: Sequence[float]) -> tuple[float, ...]:
    """Compute overflow/underflow-safe normalized exponential weights via max shifting."""
    if not scores:
        return ()
    for score in scores:
        if not math.isfinite(score):
            raise ValueError(f"non-finite score in normalize_shifted_scores: {score}")
    max_score = max(scores)
    shifted_exps = [math.exp(max(score - max_score, -745.0)) for score in scores]
    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scores)
        return tuple(uniform for _ in scores)
    return tuple(val / denom for val in shifted_exps)


def _clamp01(value: float) -> float:
    return 0.0 if value <= 0.0 else (1.0 if value >= 1.0 else value)


def _is_swell_reason(reason: str) -> bool:
    return reason.startswith(_SWELL_REASON_PREFIX) or reason == "NON_FINITE_SWELL"


class SwellWindowFenceService:
    """Enforces swell safety bounds, overflow-safe weights, and bounded rolling drift checks.

    The fence is the single owner of swell admission: :meth:`admit` removes over-limit and
    non-finite-swell stations *before* they reach sector statistics, fixed-point reduction,
    or ranking gradients, so they never enter the summary or the deployment schedule.
    """

    def __init__(
        self,
        active_rule: VoyageRuleVersion,
        baseline_swell_m: float = 2.0,
        baseline_swell_std: float = 0.8,
        window_capacity: int = 64,
    ) -> None:
        self._rule = active_rule
        self._baseline_swell_m = baseline_swell_m
        self._baseline_swell_std = max(0.25, baseline_swell_std)
        self._window_capacity = max(8, window_capacity)
        self._swell_window: deque[float] = deque(maxlen=self._window_capacity)
        self._recent_quarantines: deque[str] = deque(maxlen=self._window_capacity)

    @property
    def rule_version(self) -> int:
        return self._rule.version

    @property
    def recent_quarantines(self) -> tuple[str, ...]:
        return tuple(self._recent_quarantines)

    @property
    def baseline_swell_m(self) -> float:
        return self._baseline_swell_m

    @property
    def baseline_swell_std(self) -> float:
        return self._baseline_swell_std

    def apply_rule(self, new_rule: VoyageRuleVersion, reset_window: bool = False) -> None:
        """Propagate updated voyage rule thresholds to the swell window fence."""
        new_rule.validate()
        self._rule = new_rule
        if reset_window:
            self._swell_window.clear()
            self._recent_quarantines.clear()

    def current_telemetry(self) -> SwellTelemetrySnapshot:
        count = len(self._swell_window)
        if count == 0:
            mean_swell = self._baseline_swell_m
            drift_score = 0.0
        else:
            mean_swell = math.fsum(self._swell_window) / count
            drift_score = abs(mean_swell - self._baseline_swell_m) / self._baseline_swell_std
        return SwellTelemetrySnapshot(
            rule_version=self._rule.version,
            window_size=count,
            window_capacity=self._window_capacity,
            rolling_mean_swell_m=mean_swell,
            baseline_swell_m=self._baseline_swell_m,
            drift_score=drift_score,
            drift_alert=drift_score > self._rule.drift_alert_threshold,
        )

    def candidate_drift_score(self, swell_height_m: float) -> float:
        """Per-candidate sea-state departure, partition-independent and replayable."""
        if not math.isfinite(swell_height_m):
            return math.inf
        return abs(swell_height_m - self._baseline_swell_m) / self._baseline_swell_std

    def drift_penalty(self, swell_height_m: float) -> float:
        """Ranking penalty that grows with sea state once the critical alert band is crossed.

        Only elevated seas are penalised (calm windows are never punished for being calm), and
        the term is a pure function of the candidate's own swell, so whole-batch, split-batch,
        shuffled, and sharded evaluations rank identically.
        """
        if not swell_height_m > self._baseline_swell_m:  # also false for NaN
            return 0.0
        drift = (swell_height_m - self._baseline_swell_m) / self._baseline_swell_std
        threshold = self._rule.drift_alert_threshold
        if drift <= threshold:
            return 0.0
        ratio = swell_height_m / self._rule.max_swell_m
        near_limit = 1.0 if ratio >= 1.0 else ratio
        return DRIFT_PENALTY_STRENGTH * (drift - threshold) * near_limit

    def admit(
        self,
        candidates: Iterable[NormalizedCandidate],
        observe_swell: bool = True,
    ) -> SwellAdmission:
        """Quarantine over-limit/non-finite swells and bound the rolling observation window.

        Quarantined candidates are returned with ``mask_active=False`` so every downstream
        module (sector scaler, fixed-point reducer, gradient accumulator, ranker) contributes
        exactly zero for them while the audit trail keeps the original swell value.
        """
        ordered = sorted(candidates, key=lambda c: c.commit_id)
        admitted: list[NormalizedCandidate] = []
        quarantined_ids: list[str] = []
        status_by_id: dict[str, FenceSlotStatus] = {}
        reason_by_id: dict[str, str] = {}
        observed: list[float] = []

        for cand in ordered:
            if not cand.mask_active:
                status_by_id[cand.commit_id] = FenceSlotStatus.MASKED_EXCLUDED
                reason_by_id[cand.commit_id] = cand.mask_reason
                admitted.append(cand)
                continue
            swell = cand.swell_height_m
            if not math.isfinite(swell):
                status_by_id[cand.commit_id] = FenceSlotStatus.QUARANTINED_NON_FINITE
                reason_by_id[cand.commit_id] = "NON_FINITE_SWELL"
                quarantined_ids.append(cand.commit_id)
                self._recent_quarantines.append(cand.commit_id)
                admitted.append(replace(cand, mask_active=False, mask_reason="NON_FINITE_SWELL"))
                continue
            if swell > self._rule.max_swell_m:
                reason = f"{_SWELL_REASON_PREFIX}{self._rule.max_swell_m:.2f}M"
                status_by_id[cand.commit_id] = FenceSlotStatus.QUARANTINED_SWELL
                reason_by_id[cand.commit_id] = reason
                quarantined_ids.append(cand.commit_id)
                self._recent_quarantines.append(cand.commit_id)
                admitted.append(replace(cand, mask_active=False, mask_reason=reason))
                continue
            status_by_id[cand.commit_id] = FenceSlotStatus.ELIGIBLE
            reason_by_id[cand.commit_id] = "PASS"
            admitted.append(cand)
            observed.append(swell)

        if observe_swell:
            for swell in observed:
                self._swell_window.append(swell)

        eligible_count = sum(
            1 for s in status_by_id.values() if s is FenceSlotStatus.ELIGIBLE
        )
        return SwellAdmission(
            candidates=tuple(admitted),
            admitted_count=eligible_count,
            quarantined_ids=tuple(quarantined_ids),
            status_by_id=status_by_id,
            reason_by_id=reason_by_id,
        )

    def _classify_card(
        self,
        card: RankScoreCard,
        admission: SwellAdmission | None,
    ) -> tuple[FenceSlotStatus, str]:
        if not card.mask_active:
            if admission is not None:
                status = admission.status_by_id.get(card.commit_id)
                if status is not None:
                    return status, admission.reason_by_id.get(card.commit_id, card.mask_reason)
            if _is_swell_reason(card.mask_reason):
                return (
                    FenceSlotStatus.QUARANTINED_SWELL
                    if card.mask_reason.startswith(_SWELL_REASON_PREFIX)
                    else FenceSlotStatus.QUARANTINED_NON_FINITE,
                    card.mask_reason,
                )
            return FenceSlotStatus.MASKED_EXCLUDED, card.mask_reason
        if not math.isfinite(card.raw_logit) or not math.isfinite(card.swell_height_m):
            return FenceSlotStatus.QUARANTINED_NON_FINITE, "NON_FINITE_SCORE"
        if card.swell_height_m > self._rule.max_swell_m:
            return (
                FenceSlotStatus.QUARANTINED_SWELL,
                f"{_SWELL_REASON_PREFIX}{self._rule.max_swell_m:.2f}M",
            )
        return FenceSlotStatus.ELIGIBLE, "PASS"

    def evaluate_score_cards(
        self,
        cards: Iterable[RankScoreCard],
        feature_context: Iterable[ScaledStationFeature] = (),
        admission: SwellAdmission | None = None,
        deployment_contexts: Iterable[DeploymentContext] = (),
        observe_swell: bool = True,
    ) -> FenceReport:
        """Quarantine unsafe swell slots and compute order-invariant, sea-state-aware weights."""
        _ = tuple(feature_context)
        ordered_cards = list(cards)
        if any(
            ordered_cards[i].commit_id > ordered_cards[i + 1].commit_id
            for i in range(len(ordered_cards) - 1)
        ):
            ordered_cards.sort(key=lambda c: c.commit_id)
        count = len(ordered_cards)
        statuses: list[int] = []
        reasons: list[str] = []
        eligible_cards: list[RankScoreCard] = []
        eligible_index_at: list[int] = []
        quarantined_ids: list[str] = []
        masked_count = 0

        if admission is None:
            max_swell = self._rule.max_swell_m
            swell_reason = f"{_SWELL_REASON_PREFIX}{max_swell:.2f}M"
            for card in ordered_cards:
                # Inlined _classify_card for the hot path (called once per card per batch).
                if not card.mask_active:
                    code = _MASKED_CODE
                    reason = card.mask_reason
                elif not math.isfinite(card.raw_logit) or not math.isfinite(card.swell_height_m):
                    code = _QUARANTINED_NON_FINITE_CODE
                    reason = "NON_FINITE_SCORE"
                elif card.swell_height_m > max_swell:
                    code = _QUARANTINED_SWELL_CODE
                    reason = swell_reason
                else:
                    code = _ELIGIBLE_CODE
                    reason = "PASS"
                statuses.append(code)
                reasons.append(reason)
                if code == _ELIGIBLE_CODE:
                    eligible_index_at.append(len(eligible_cards))
                    eligible_cards.append(card)
                    if observe_swell:
                        self._swell_window.append(card.swell_height_m)
                    continue
                eligible_index_at.append(-1)
                if code == _MASKED_CODE:
                    masked_count += 1
                else:
                    quarantined_ids.append(card.commit_id)
                    self._recent_quarantines.append(card.commit_id)
        else:
            # Admission already classified every candidate; reuse those verdicts verbatim.
            status_map = admission.status_by_id
            reason_map = admission.reason_by_id
            for card in ordered_cards:
                status = status_map.get(card.commit_id)
                if status is None:
                    status, reason = self._classify_card(card, None)
                else:
                    reason = reason_map.get(card.commit_id, card.mask_reason)
                if status is FenceSlotStatus.ELIGIBLE and not math.isfinite(card.raw_logit):
                    status, reason = FenceSlotStatus.QUARANTINED_NON_FINITE, "NON_FINITE_SCORE"
                code = _CODE_BY_STATUS[status]
                statuses.append(code)
                reasons.append(reason)
                if code == _ELIGIBLE_CODE:
                    eligible_index_at.append(len(eligible_cards))
                    eligible_cards.append(card)
                    if observe_swell:
                        self._swell_window.append(card.swell_height_m)
                    continue
                eligible_index_at.append(-1)
                if code == _MASKED_CODE:
                    masked_count += 1
                else:
                    quarantined_ids.append(card.commit_id)

        eligible_count = len(eligible_cards)
        # Fast path: below the drift-penalty onset every swell is calm, so the penalty is
        # identically zero and ranking can use raw logits directly.
        penalty_onset = self._baseline_swell_m + (
            self._rule.drift_alert_threshold * self._baseline_swell_std
        )
        if eligible_count and max(c.swell_height_m for c in eligible_cards) > penalty_onset:
            penalties = [self.drift_penalty(c.swell_height_m) for c in eligible_cards]
            adjusted = [c.raw_logit - p for c, p in zip(eligible_cards, penalties)]
        else:
            penalties = [0.0] * eligible_count
            adjusted = [c.raw_logit for c in eligible_cards]
        norm_values = normalize_shifted_scores(adjusted) if eligible_count else ()
        rank_of_eligible = [0] * eligible_count
        # Stable sort keeps commit_id tie-break order because eligible_cards is canonical.
        for rank, idx in enumerate(
            sorted(range(eligible_count), key=adjusted.__getitem__, reverse=True), start=1
        ):
            rank_of_eligible[idx] = rank

        telemetry = self.current_telemetry()
        attenuation = (
            max(0.25, 1.0 / (1.0 + telemetry.drift_score))
            if telemetry.drift_alert
            else 1.0
        )
        verdicts = (
            self._build_verdicts(
                ordered_cards, statuses, reasons, rank_of_eligible, eligible_index_at,
                telemetry, deployment_contexts,
            )
            if deployment_contexts
            else ()
        )
        results: list[NormalizedSlotWeight] = []
        zero = 0.0
        for pos in range(count):
            card = ordered_cards[pos]
            eidx = eligible_index_at[pos]
            eligible = eidx >= 0
            results.append(
                NormalizedSlotWeight(
                    card.commit_id, card.station_id, card.vessel_id, card.slot_id,
                    card.sector_id,
                    card.raw_logit if math.isfinite(card.raw_logit) else 0.0,
                    norm_values[eidx] if eligible else 0.0,
                    card.swell_height_m if math.isfinite(card.swell_height_m) else 0.0,
                    _STATUS_BY_CODE[statuses[pos]],
                    reasons[pos],
                    adjusted[eidx] if eligible else zero,
                    penalties[eidx] if eligible else zero,
                    rank_of_eligible[eidx] if eligible else 0,
                )
            )

        return FenceReport(
            rule_version=self._rule.version,
            weights=tuple(results),
            eligible_count=eligible_count,
            quarantined_count=len(quarantined_ids),
            masked_count=masked_count,
            weight_sum=math.fsum(norm_values),
            max_eligible_logit=max((c.raw_logit for c in eligible_cards), default=None),
            quarantined_ids=tuple(quarantined_ids),
            telemetry=telemetry,
            recommended_attenuation=attenuation,
            drift_penalty_applied=any(p > 0.0 for p in penalties),
            verdicts=verdicts,
        )

    def _build_verdicts(
        self,
        ordered_cards: Sequence[RankScoreCard],
        statuses: Sequence[int],
        reasons: Sequence[str],
        rank_of_eligible: Sequence[int],
        eligible_index_at: Sequence[int],
        telemetry: SwellTelemetrySnapshot,
        deployment_contexts: Iterable[DeploymentContext],
    ) -> tuple[DeploymentVerdict, ...]:
        contexts = {ctx.commit_id: ctx for ctx in deployment_contexts}
        if not contexts:
            return ()
        max_swell = self._rule.max_swell_m
        trial_start = TRIAL_SWELL_FRACTION * max_swell
        band_width = max(max_swell - trial_start, 1e-12)
        verdicts: list[DeploymentVerdict] = []
        for pos, card in enumerate(ordered_cards):
            ctx = contexts.get(card.commit_id)
            if ctx is None:
                continue
            status, reason = _STATUS_BY_CODE[statuses[pos]], reasons[pos]
            swell = ctx.swell_height_m
            eidx = eligible_index_at[pos]
            rank = rank_of_eligible[eidx] if eidx >= 0 else 0
            schedule_pressure = max(0.0, ctx.transit_hours) / 24.0
            drift = self.candidate_drift_score(swell)
            drift_reported = drift if math.isfinite(drift) else 0.0

            if status is FenceSlotStatus.MASKED_EXCLUDED:
                action, code = DeploymentAction.HOLD, f"HOLD_{reason or 'MASKED'}"
                risk, extra_days = 0.0, 0.0
                rationale = (
                    f"Slot masked as {reason or 'MASKED'}; no deployment can be scheduled."
                )
            elif status is FenceSlotStatus.QUARANTINED_NON_FINITE:
                action, code = DeploymentAction.HOLD, "HOLD_NON_FINITE_SEA_STATE"
                risk, extra_days = 1.0, schedule_pressure
                rationale = (
                    "Non-finite sea-state reading; hold to protect the winch and re-spend "
                    f"{schedule_pressure:.2f} vessel-days on the next window."
                )
            elif status is FenceSlotStatus.QUARANTINED_SWELL:
                action, code = DeploymentAction.HOLD, "HOLD_SWELL_EXCEEDANCE"
                risk, extra_days = 1.0, schedule_pressure
                rationale = (
                    f"Swell {swell:.2f} m exceeds the {max_swell:.2f} m limit; hold to protect "
                    f"the winch, re-spending {schedule_pressure:.2f} vessel-days."
                )
            else:
                band_risk = _clamp01((swell - trial_start) / band_width)
                drifty = drift_reported > self._rule.drift_alert_threshold
                risk = band_risk if not drifty else max(band_risk, _clamp01(
                    (drift_reported - self._rule.drift_alert_threshold) / max(
                        self._rule.drift_alert_threshold, 1e-12
                    )
                ))
                if (swell >= trial_start or drifty) and risk > 0.0:
                    if schedule_pressure >= SCHEDULE_PRESSURE_THRESHOLD_DAYS and risk <= TRIAL_MAX_RISK:
                        action = DeploymentAction.TRIAL
                        code = "TRIAL_NEAR_LIMIT_SCHEDULE_PRESSURE"
                        extra_days = risk * TRIAL_ABORT_TURNAROUND_DAYS
                        rationale = (
                            f"Swell {swell:.2f} m is inside the {trial_start:.2f}-{max_swell:.2f} m "
                            f"trial band with {schedule_pressure:.2f} vessel-days committed; trial "
                            f"deployment risks {risk:.2f} abort likelihood (~{extra_days:.2f} vessel-days)."
                        )
                    else:
                        action = DeploymentAction.HOLD
                        code = "HOLD_NEAR_LIMIT_WAIT_WINDOW"
                        extra_days = schedule_pressure
                        rationale = (
                            f"Swell {swell:.2f} m sits in the trial band but schedule pressure "
                            f"{schedule_pressure:.2f} vessel-days is below the "
                            f"{SCHEDULE_PRESSURE_THRESHOLD_DAYS:.2f}-day threshold; hold for a calmer window."
                        )
                else:
                    action, code = DeploymentAction.PROCEED, "PROCEED_CLEAR_MARGIN"
                    risk, extra_days = 0.0, 0.0
                    rationale = (
                        f"Swell {swell:.2f} m is below the {trial_start:.2f} m trial band; deploy as scheduled."
                    )

            evidence = self._evidence_digest(
                ctx, swell, action, code, drift_reported, schedule_pressure
            )
            verdicts.append(
                DeploymentVerdict(
                    commit_id=card.commit_id,
                    station_id=card.station_id,
                    vessel_id=card.vessel_id,
                    slot_id=card.slot_id,
                    sector_id=card.sector_id,
                    action=action,
                    rationale_code=code,
                    rationale=rationale,
                    fence_status=status,
                    swell_height_m=swell,
                    max_swell_m=max_swell,
                    swell_margin_m=max_swell - swell,
                    drift_score=drift_reported,
                    drift_alert=telemetry.drift_alert,
                    transit_hours=ctx.transit_hours,
                    schedule_pressure_days=schedule_pressure,
                    exceedance_risk=risk,
                    expected_extra_vessel_days=extra_days,
                    rank=rank,
                    evidence_digest=evidence,
                )
            )
        return tuple(verdicts)

    def _evidence_digest(
        self,
        ctx: DeploymentContext,
        swell: float,
        action: DeploymentAction,
        code: str,
        drift: float,
        schedule_pressure: float,
    ) -> str:
        # Deliberately excludes the batch-local rank ordinal: the rank changes as new batches
        # arrive, while this digest must stay stable for the same inputs to be reviewable.
        payload = (
            f"v{self._rule.version}|{ctx.commit_id}|swell={swell:.6f}|"
            f"max={self._rule.max_swell_m:.6f}|baseline={self._baseline_swell_m:.6f}|"
            f"std={self._baseline_swell_std:.6f}|drift={drift:.6f}|"
            f"alert_thr={self._rule.drift_alert_threshold:.6f}|transit={ctx.transit_hours:.6f}|"
            f"priority={ctx.priority_label:.6f}|pressure={schedule_pressure:.6f}|"
            f"trial_frac={TRIAL_SWELL_FRACTION:.6f}|sched_thr={SCHEDULE_PRESSURE_THRESHOLD_DAYS:.6f}|"
            f"action={action.value}|code={code}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
