import unittest
from experiments.enterprise_gpu_cluster_reliability_dcgm_xid_sdc_canary_auto_remediation_sizer.run import (
    evaluate_enterprise_gpu_cluster_reliability_sizer,
)


class TestEnterpriseGpuClusterReliabilitySizer(unittest.TestCase):
    def test_enterprise_gpu_cluster_reliability_metrics(self) -> None:
        res = evaluate_enterprise_gpu_cluster_reliability_sizer()
        self.assertEqual(res["guide_id"], 886)
        base = res["baseline_reactive_manual_remediation"]
        tgt = res["target_automated_dcgm_sdc_canary_10s_healing"]
        self.assertEqual(base["required_spare_headroom_h200_gpus"], 32)
        self.assertEqual(tgt["required_spare_headroom_h200_gpus"], 8)
        self.assertEqual(tgt["mttr_seconds"], 10.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 1.72, places=2)


if __name__ == "__main__":
    unittest.main()
