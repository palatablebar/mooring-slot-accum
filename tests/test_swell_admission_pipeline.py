"""Regression tests for pre-summary swell admission, sea-state ranking, and replay accounting."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from mooring_slot_accum import MooringAllocationPipeline
from mooring_slot_accum.buoy_station_intake import StationSlotCandidate
from mooring_slot_accum.mooring_replay_bench import generate_synthetic_candidates
from mooring_slot_accum.swell_window_fence import (
    DeploymentAction,
    SwellWindowFenceService,
)
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion

WM = 1_760_000_000


def _cand(
    station_id: str, sector: str = "SEC-A", depth: float = 5_000.0, seq: int = 1,
    swell: float = 1.5, transit: float = 12.0, priority: float = 0.5,
    zone: str = "OPEN",
) -> StationSlotCandidate:
    return StationSlotCandidate(
        station_id, "VES-01", "SLOT-01", sector, WM - 60, seq, depth, 1.0,
        transit, swell, priority, zone,
    )


class TestSwellExceedanceLeavesSummary(unittest.TestCase):
    """A. Over-limit stations must not enter the summary or the schedule."""

    def test_over_limit_station_is_absent_from_summary_weights_and_gradients(self) -> None:
        clean = [_cand("S1", depth=5000.0, swell=1.5), _cand("S2", depth=5010.0, swell=1.6, seq=2)]
        polluted = clean + [
            _cand("S9", depth=9999.0, seq=9, swell=9.0, transit=400.0, priority=1.0)
        ]
        p_clean = MooringAllocationPipeline(initial_watermark_ts=WM)
        r_clean = p_clean.submit_batch("clean", clean, watermark_ts=WM)
        agg_clean = p_clean.get_state()["aggregate"]
        p_clean.close()

        p_bad = MooringAllocationPipeline(initial_watermark_ts=WM)
        r_bad = p_bad.submit_batch("polluted", polluted, watermark_ts=WM)
        agg_bad = p_bad.get_state()["aggregate"]
        p_bad.close()

        self.assertEqual(r_bad.active_count, 2)
        self.assertEqual(r_bad.swell_quarantined_count, 1)
        self.assertEqual(agg_clean["digest"], agg_bad["digest"])
        self.assertEqual(agg_clean["mean_composite"], agg_bad["mean_composite"])
        self.assertEqual(agg_clean["variance_composite"], agg_bad["variance_composite"])
        self.assertEqual(r_clean.weights, r_bad.weights)

        bad_rows = {row["station_id"]: row for row in r_bad.allocations}
        self.assertEqual(bad_rows["S9"]["normalized_weight"], 0.0)
        self.assertEqual(bad_rows["S9"]["status"], "QUARANTINED_SWELL")
        self.assertEqual(bad_rows["S9"]["rank"], 0)

    def test_quarantined_station_is_not_in_gradient_sample_count(self) -> None:
        p = MooringAllocationPipeline(initial_watermark_ts=WM)
        r = p.submit_batch(
            "grad", [_cand("G1"), _cand("G2", seq=2, swell=8.0, depth=8000.0)], watermark_ts=WM
        )
        p.close()
        self.assertEqual(r.active_count, 1)
        # bias weight moved by a single sample only (lr * clipped grad of one sample).
        self.assertNotEqual(r.weights["bias_w"], 0.15)


class TestAlertRearrangesRanking(unittest.TestCase):
    """B. The critical alert must visibly change the order under current sea state."""

    def test_same_priority_near_limit_station_drops_below_calm_station(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1", max_swell_m=4.5,
                                 drift_alert_threshold=1.8)
        fence = SwellWindowFenceService(rule, baseline_swell_m=2.0, baseline_swell_std=0.8)
        from mooring_slot_accum.vessel_rank_accum import RankScoreCard

        def card(idx: int, logit: float, swell: float) -> RankScoreCard:
            return RankScoreCard(
                f"STA-{idx:03d}|VES|SLOT|1|{idx}", f"STA-{idx:03d}", "VES", "SLOT",
                "SEC-A", 1, logit, 0.5, swell, True, "ACTIVE",
            )

        calm = card(1, 1.0, 2.0)
        rough = card(2, 1.2, 4.2)  # higher raw logit but heavy sea
        report = fence.evaluate_score_cards([calm, rough])
        by_id = {w.station_id: w for w in report.weights}
        self.assertTrue(report.drift_penalty_applied)
        self.assertGreater(by_id["STA-002"].drift_penalty, 0.0)
        self.assertLess(by_id["STA-002"].adjusted_logit, by_id["STA-001"].adjusted_logit)
        self.assertEqual(by_id["STA-001"].rank, 1)
        self.assertEqual(by_id["STA-002"].rank, 2)

    def test_fence_ranking_matches_across_single_micro_shuffled_and_sharded_modes(self) -> None:
        # The five-mode contract fits sector profiles once and compares presentation order.
        # Full/single/micro/shuffled/sharded must agree on weights, ranks, and quarantine.
        from mooring_slot_accum.mooring_replay_bench import MooringReplayBenchService

        cands = generate_synthetic_candidates(20, WM, seed=5)
        bench = MooringReplayBenchService()
        report = bench.run_five_mode_parity(
            cands, VoyageRuleVersion(version=1, rule_name="v1"), WM, micro_batch_size=4,
            num_shards=3,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.quarantine_consistent)
        self.assertTrue(report.fence_digests_identical)
        self.assertLessEqual(report.max_delta, 1e-12)
        self.assertEqual(
            len(report.mode_snapshots), 6,
            "full/single/micro/shuffled/sharded/padded modes must all be evaluated",
        )


class TestReplayAccounting(unittest.TestCase):
    """C/D. Restart replay must not double-count, drop, or lose retractions."""

    def test_restart_replay_is_exact_and_retraction_survives_restart(self) -> None:
        cands = generate_synthetic_candidates(20, WM, seed=9)
        with tempfile.TemporaryDirectory() as tmp:
            db = str(pathlib.Path(tmp) / "mooring.db")
            p1 = MooringAllocationPipeline(db_path=db, initial_watermark_ts=WM)
            first = p1.submit_batch("b1", cands, watermark_ts=WM)
            agg_first = p1.get_state()["aggregate"]
            p1.close()

            p2 = MooringAllocationPipeline(db_path=db, initial_watermark_ts=WM)
            replay = p2.submit_batch("b1", cands, watermark_ts=WM)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.active_count, first.active_count)
            self.assertEqual(replay.quarantined_count, first.quarantined_count)
            self.assertEqual(p2.get_state()["aggregate"], agg_first)

            target = cands[0].commit_id()
            retract = p2.submit_batch("b2", [], watermark_ts=WM, retract_ids=[target])
            self.assertEqual(retract.retracted_ids, (target,))
            after = p2.get_state()["aggregate"]
            self.assertEqual(after["active_count"], agg_first["active_count"] - 1)
            p2.close()

            p3 = MooringAllocationPipeline(db_path=db, initial_watermark_ts=WM)
            self.assertEqual(p3.get_state()["aggregate"], after)
            # Retracting again after restart is idempotent and changes nothing.
            again = p3.submit_batch("b3", [], watermark_ts=WM, retract_ids=[target])
            self.assertEqual(again.retracted_ids, ())
            self.assertEqual(p3.get_state()["aggregate"], after)
            p3.close()

    def test_restart_rescales_with_persisted_sector_profiles(self) -> None:
        batch1 = [_cand("A1", "SEC-A", 4100.0, 1), _cand("A2", "SEC-A", 4200.0, 2)]
        batch2 = [_cand("A3", "SEC-A", 4300.0, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            db = str(pathlib.Path(tmp) / "m.db")
            p1 = MooringAllocationPipeline(db_path=db, initial_watermark_ts=WM)
            p1.submit_batch("b1", batch1, watermark_ts=WM)
            p1.close()
            p2 = MooringAllocationPipeline(db_path=db, initial_watermark_ts=WM)
            p2.submit_batch("b2", batch2, watermark_ts=WM)
            restarted = p2.get_state()["aggregate"]
            p2.close()

            p3 = MooringAllocationPipeline(initial_watermark_ts=WM)
            p3.submit_batch("b1", batch1, watermark_ts=WM)
            p3.submit_batch("b2", batch2, watermark_ts=WM)
            contiguous = p3.get_state()["aggregate"]
            p3.close()
        self.assertEqual(restarted, contiguous)

    def test_zero_variance_sector_replays_without_double_count(self) -> None:
        batch = [
            _cand("Z1", "SEC-CALM", 5000.0, 1),
            _cand("Z2", "SEC-CALM", 5000.0, 2),
            _cand("N1", "SEC-A", 4000.0, 3, zone="NO_GO_ZONE"),
            _cand("P1", "SEC-A", 4000.0, 4, zone="PADDING_SLOT"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db = str(pathlib.Path(tmp) / "m.db")
            p1 = MooringAllocationPipeline(db_path=db, initial_watermark_ts=WM)
            p1.submit_batch("z1", batch, watermark_ts=WM)
            p1.close()
            p2 = MooringAllocationPipeline(db_path=db, initial_watermark_ts=WM)
            result = p2.submit_batch("z1", batch, watermark_ts=WM)
            state = p2.get_state()["aggregate"]
            p2.close()
        self.assertTrue(result.idempotent_replay)
        self.assertEqual(state["active_count"], 2)
        self.assertEqual(state["masked_ignored_count"], 2)
        self.assertEqual(state["variance_composite"], 0.0)


class TestReviewableDeploymentVerdict(unittest.TestCase):
    """E. HOLD/TRIAL/PROCEED must be auditable and reproducible."""

    def test_verdicts_cover_every_admitted_and_quarantined_candidate(self) -> None:
        cands = [
            _cand("CALM", swell=1.2, transit=12.0),
            _cand("ROUGH", swell=4.2, transit=90.0, seq=2),
            _cand("STORM", swell=6.5, transit=90.0, seq=3),
            _cand("CLOSED", zone="NO_GO_ZONE", seq=4),
        ]
        p = MooringAllocationPipeline(initial_watermark_ts=WM)
        r = p.submit_batch("verdict", cands, watermark_ts=WM)
        p.close()
        verdicts = {v["station_id"]: v for v in r.verdicts}
        self.assertEqual(set(verdicts), {"CALM", "ROUGH", "STORM", "CLOSED"})
        self.assertEqual(verdicts["CALM"]["action"], DeploymentAction.PROCEED.value)
        self.assertEqual(verdicts["STORM"]["action"], DeploymentAction.HOLD.value)
        self.assertEqual(verdicts["CLOSED"]["action"], DeploymentAction.HOLD.value)
        self.assertEqual(verdicts["ROUGH"]["action"], DeploymentAction.TRIAL.value)
        for row in r.verdicts:
            self.assertTrue(row["evidence_digest"])
            self.assertIn("rationale", row)
            self.assertGreaterEqual(row["expected_extra_vessel_days"], 0.0)

    def test_verdict_is_reproducible_and_schedule_aware(self) -> None:
        near_limit = _cand("NEAR", swell=4.2, transit=12.0, priority=0.6)
        near_limit_long = _cand("NEARLONG", swell=4.2, transit=120.0, priority=0.6, seq=2)
        p1 = MooringAllocationPipeline(initial_watermark_ts=WM)
        first = p1.submit_batch("v1", [near_limit, near_limit_long], watermark_ts=WM)
        p1.close()
        p2 = MooringAllocationPipeline(initial_watermark_ts=WM)
        second = p2.submit_batch("v1", [near_limit, near_limit_long], watermark_ts=WM)
        p2.close()
        by_station = {v["station_id"]: v for v in first.verdicts}
        repeat = {v["station_id"]: v for v in second.verdicts}
        self.assertEqual(by_station["NEAR"]["action"], DeploymentAction.HOLD.value)
        self.assertEqual(by_station["NEARLONG"]["action"], DeploymentAction.TRIAL.value)
        self.assertEqual(by_station["NEARLONG"]["evidence_digest"],
                         repeat["NEARLONG"]["evidence_digest"])


if __name__ == "__main__":
    unittest.main()
