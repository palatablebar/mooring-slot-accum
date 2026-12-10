"""Swell exceedance fencing, drift monitoring, and overflow-safe weight normalization."""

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
from mooring_slot_accum.swell_window_fence.service import (
    SwellWindowFenceService,
    normalize_shifted_scores,
)

__all__ = [
    "DeploymentAction",
    "DeploymentContext",
    "DeploymentVerdict",
    "FenceReport",
    "FenceSlotStatus",
    "NormalizedSlotWeight",
    "SwellAdmission",
    "SwellTelemetrySnapshot",
    "SwellWindowFenceService",
    "normalize_shifted_scores",
]
