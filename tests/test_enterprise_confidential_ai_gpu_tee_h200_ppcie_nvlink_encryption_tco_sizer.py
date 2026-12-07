import unittest
from experiments.enterprise_confidential_ai_gpu_tee_h200_ppcie_nvlink_encryption_tco_sizer.run import (
    evaluate_enterprise_confidential_ai_tee_sizer,
)


class TestEnterpriseConfidentialAiTeeSizer(unittest.TestCase):
    def test_enterprise_confidential_ai_tee_metrics(self) -> None:
        res = evaluate_enterprise_confidential_ai_tee_sizer()
        self.assertEqual(res["guide_id"], 882)
        base = res["baseline_unoptimized_pcie_bounce_tee"]
        tgt = res["target_ppcie_nvlink_coalesced_dma_tee"]
        self.assertEqual(base["h200_gpus"], 64)
        self.assertEqual(tgt["h200_gpus"], 36)
        self.assertEqual(tgt["relative_speed_of_bare_metal_pct"], 94.2)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 2.02, places=2)


if __name__ == "__main__":
    unittest.main()
