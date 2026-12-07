import unittest
from experiments.enterprise_heterogeneous_gpu_pd_disaggregation_h100_b200_prefill_h200_decode_sizer.run import (
    evaluate_heterogeneous_gpu_pd_sizer,
)


class TestEnterpriseHeterogeneousGpuPdSizer(unittest.TestCase):
    def test_heterogeneous_pd_metrics(self) -> None:
        res = evaluate_heterogeneous_gpu_pd_sizer()
        self.assertEqual(res["guide_id"], 842)
        base = res["baseline_homogeneous_h200_colocated"]
        tgt = res["target_heterogeneous_pd_h100_h200"]
        self.assertEqual(base["total_gpus"], 80)
        self.assertEqual(tgt["total_gpus"], 32)
        self.assertEqual(tgt["prefill_gpus"] + tgt["decode_gpus"], 32)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.52, places=2)


if __name__ == "__main__":
    unittest.main()
