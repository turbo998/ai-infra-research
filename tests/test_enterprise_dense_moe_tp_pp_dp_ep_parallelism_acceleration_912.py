import unittest
from experiments.enterprise_dense_moe_tp_pp_dp_ep_parallelism_acceleration_912.run import evaluate_parallelism_acceleration_912


class TestEnterpriseParallelismAcceleration912(unittest.TestCase):
    def test_parallelism_metrics(self) -> None:
        res = evaluate_parallelism_acceleration_912()
        self.assertEqual(res["guide_id"], 912)
        self.assertEqual(res["h5_id"], 527)
        target = res["target_golden_parallelism"]
        self.assertEqual(target["required_h200_gpus"], 32)
        self.assertEqual(target["opt_tpot_ms"], 11.8)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 4.61, places=2)


if __name__ == "__main__":
    unittest.main()
