import unittest
from experiments.enterprise_pd_disaggregation_kv_cache_rdma_dynamo_mooncake_vllm_sglang_sizer.run import (
    evaluate_pd_disaggregation_kv_rdma_sizer,
)


class TestEnterprisePdDisaggregationKvRdmaSizer(unittest.TestCase):
    def test_pd_disaggregation_metrics(self) -> None:
        res = evaluate_pd_disaggregation_kv_rdma_sizer()
        self.assertEqual(res["guide_id"], 837)
        base = res["baseline_colocated_continuous_batching"]
        tgt = res["target_pd_disaggregated_dynamo_mooncake"]
        self.assertEqual(base["total_h200_gpus"], 88)
        self.assertEqual(tgt["total_h200_gpus"], 32)
        self.assertEqual(
            tgt["prefill_h200_gpus"] + tgt["flex_dual_mode_h200_gpus"] + tgt["decode_h200_gpus"],
            tgt["total_h200_gpus"],
        )
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 4.03, places=2)


if __name__ == "__main__":
    unittest.main()
