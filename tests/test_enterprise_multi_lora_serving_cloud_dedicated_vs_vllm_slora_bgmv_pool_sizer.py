import unittest
from experiments.enterprise_multi_lora_serving_cloud_dedicated_vs_vllm_slora_bgmv_pool_sizer.run import (
    evaluate_enterprise_multi_lora_serving_sizer,
)


class TestEnterpriseMultiLoraServingSizer(unittest.TestCase):
    def test_enterprise_multi_lora_serving_metrics(self) -> None:
        res = evaluate_enterprise_multi_lora_serving_sizer()
        self.assertEqual(res["guide_id"], 862)
        base = res["baseline_dedicated_per_tenant_deployments"]
        tgt = res["target_shared_vllm_slora_bgmv_pool"]
        self.assertEqual(base["total_h200_gpus"], 96)
        self.assertEqual(tgt["total_h200_gpus"], 24)
        self.assertEqual(tgt["pcie_pinned_lora_swap_latency_ms"], 2.4)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
