import unittest
from experiments.enterprise_parallelism_tp_pp_dp_ep_speculative_fp8_dense_moe_sizer.run import (
    evaluate_parallelism_acceleration_sizer,
)


class TestEnterpriseParallelismAccelerationSizer(unittest.TestCase):
    def test_parallelism_acceleration_metrics(self) -> None:
        res = evaluate_parallelism_acceleration_sizer()
        self.assertEqual(res["guide_id"], 838)
        base = res["baseline_naive_cross_node_tp"]
        tgt = res["target_hybrid_dp_ep_adaptive_mtp_fp8"]
        self.assertEqual(base["total_h200_gpus"], 112)
        self.assertEqual(tgt["total_h200_gpus"], 36)
        self.assertEqual(tgt["speculative_batch_breakeven"], 36)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 5.47, places=2)


if __name__ == "__main__":
    unittest.main()
