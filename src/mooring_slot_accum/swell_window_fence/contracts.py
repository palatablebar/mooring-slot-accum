"""Data contracts for swell window fencing and overflow-safe normalized ranking weights."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class FenceSlotStatus(str, Enum):
    """Decision state assigned to each candidate mooring window by the swell fence."""

    ELIGIBLE = "ELIGIBLE"
    QUARANTINED_SWELL = "QUARANTINED_SWELL"
    QUARANTINED_NON_FINITE = "QUARANTINED_NON_FINITE"
    MASKED_EXCLUDED = "MASKED_EXCLUDED"


class DeploymentAction(str, Enum):
    """Reviewable deployment verdict for one station/vessel slot under current sea state."""

    PROCEED = "PROCEED"
    TRIAL = "TRIAL"
    HOLD = "HOLD"


@dataclass(frozen=True)
class SwellAdmission:
    """Outcome of pre-summary swell admission; quarantined rows carry ``mask_active=False``."""

    candidates: tuple[Any, ...]
    admitted_count: int
    quarantined_ids: tuple[str, ...]
    status_by_id: dict[str, FenceSlotStatus]
    reason_by_id: dict[str, str]

    @property
    def quarantined_count(self) -> int:
        return len(self.quarantined_ids)


@dataclass(frozen=True, slots=True)
class DeploymentContext:
    """Vessel-schedule context needed to weigh a hold-against-trial deployment decision."""

    commit_id: str
    transit_hours: float
    priority_label: float
    swell_height_m: float


@dataclass(frozen=True, slots=True)
class NormalizedSlotWeight:
    """Overflow-safe normalized allocation weight for a single candidate slot."""

    commit_id: str
    station_id: str
    vessel_id: str
    slot_id: str
    sector_id: str
    raw_logit: float
    normalized_weight: float
    swell_height_m: float
    status: FenceSlotStatus
    reason: str
    adjusted_logit: float = 0.0
    drift_penalty: float = 0.0
    rank: int = 0


@dataclass(frozen=True, slots=True)
class DeploymentVerdict:
    """Auditable HOLD/TRIAL/PROCEED decision combining sea state and vessel schedule.

    The verdict intentionally exposes every input and threshold used so an operator can
    replay the decision. ``evidence_digest`` is a stable content hash of those inputs.
    """

    commit_id: str
    station_id: str
    vessel_id: str
    slot_id: str
    sector_id: str
    action: DeploymentAction
    rationale_code: str
    rationale: str
    fence_status: FenceSlotStatus
    swell_height_m: float
    max_swell_m: float
    swell_margin_m: float
    drift_score: float
    drift_alert: bool
    transit_hours: float
    schedule_pressure_days: float
    exceedance_risk: float
    expected_extra_vessel_days: float
    rank: int
    evidence_digest: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "station_id": self.station_id,
            "vessel_id": self.vessel_id,
            "slot_id": self.slot_id,
            "sector_id": self.sector_id,
            "action": self.action.value,
            "rationale_code": self.rationale_code,
            "rationale": self.rationale,
            "fence_status": self.fence_status.value,
            "swell_height_m": self.swell_height_m,
            "max_swell_m": self.max_swell_m,
            "swell_margin_m": self.swell_margin_m,
            "drift_score": self.drift_score,
            "drift_alert": self.drift_alert,
            "transit_hours": self.transit_hours,
            "schedule_pressure_days": self.schedule_pressure_days,
            "exceedance_risk": self.exceedance_risk,
            "expected_extra_vessel_days": self.expected_extra_vessel_days,
            "rank": self.rank,
            "evidence_digest": self.evidence_digest,
        }


@dataclass(frozen=True, slots=True)
class SwellTelemetrySnapshot:
    """Bounded rolling sea-state telemetry for O(1) memory drift monitoring."""

    rule_version: int
    window_size: int
    window_capacity: int
    rolling_mean_swell_m: float
    baseline_swell_m: float
    drift_score: float
    drift_alert: bool


@dataclass(frozen=True, slots=True)
class FenceReport:
    """Full output of swell window fencing and shifted-max weight normalization."""

    rule_version: int
    weights: tuple[NormalizedSlotWeight, ...]
    eligible_count: int
    quarantined_count: int
    masked_count: int
    weight_sum: float
    max_eligible_logit: float | None
    quarantined_ids: tuple[str, ...]
    telemetry: SwellTelemetrySnapshot
    recommended_attenuation: float = 1.0  # Phase-2 hook: adaptive shard downweighting
    drift_penalty_applied: bool = False
    verdicts: tuple[DeploymentVerdict, ...] = ()
