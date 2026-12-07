import unittest
from experiments.enterprise_model_weight_distribution_gds_p2p_fast_autoscaling_coldstart_sizer.run import (
    evaluate_enterprise_model_weight_autoscaling_sizer,
)


class TestEnterpriseModelWeightAutoscalingSizer(unittest.TestCase):
    def test_enterprise_model_weight_autoscaling_metrics(self) -> None:
        res = evaluate_enterprise_model_weight_autoscaling_sizer()
        self.assertEqual(res["guide_id"], 878)
        base = res["baseline_http_oci_cold_pull_warm_overprovision"]
        tgt = res["target_p2p_safetensors_gds_host_dram_autoscaling"]
        self.assertEqual(base["idle_warm_buffer_h200_gpus"], 48)
        self.assertEqual(tgt["idle_warm_buffer_h200_gpus"], 16)
        self.assertEqual(tgt["cold_replica_ready_seconds"], 6.8)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 2.31, places=2)


if __name__ == "__main__":
    unittest.main()
