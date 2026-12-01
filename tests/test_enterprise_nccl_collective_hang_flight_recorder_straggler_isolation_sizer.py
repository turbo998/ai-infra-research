import json
import unittest
from pathlib import Path
from experiments.enterprise_nccl_collective_hang_flight_recorder_straggler_isolation_sizer.run import (
    build_nccl_flight_recorder_straggler_results,
)


class TestEnterpriseNcclCollectiveHangFlightRecorderStragglerIsolationSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_nccl_flight_recorder_straggler_results()
        self.assertEqual(data["deliverable_number"], 698)

        wb = data["workload_baseline"]
        self.assertEqual(wb["cluster_size_gpus"], 512)
        self.assertEqual(wb["mttr_speedup_x"], 192.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_default_1800s_timeout_manual_bisect"]
        sb = schemes["scheme_b_short_timeout_blind_job_restart"]
        sc = schemes["scheme_c_flight_recorder_15s_straggler_warm_spare_recommended"]

        self.assertEqual(sa["cluster_effective_goodput_pct"], 76.4)
        self.assertEqual(sb["cluster_effective_goodput_pct"], 85.2)
        self.assertEqual(sc["cluster_effective_goodput_pct"], 98.6)
        self.assertEqual(sc["recovered_h200_gpus_vs_scheme_a"], 113.7)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 7418240)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_nccl_collective_hang_flight_recorder_straggler_isolation_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 698)

        expected_files = [
            "assets/svg/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer-faq-summary.svg",
            "docs/components/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer-faq.md",
            "docs/components/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer-faq.en.md",
            "docs/reports/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer.html",
            "docs/reports/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer-cards.html",
            "docs/h5/nccl-collective-hang-flight-recorder-straggler-isolation-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
