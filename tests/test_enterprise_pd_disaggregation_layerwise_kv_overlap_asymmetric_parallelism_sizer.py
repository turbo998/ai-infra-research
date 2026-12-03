import unittest
from experiments.enterprise_pd_disaggregation_layerwise_kv_overlap_asymmetric_parallelism_sizer.run import run_model


class TestEnterprisePdDisaggregationLayerwiseKvOverlapSizer(unittest.TestCase):
    def test_pd_layerwise_overlap_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 741)
        best = res["platforms"][-1]
        self.assertEqual(best["h200_gpus"], 32)
        self.assertEqual(best["sla_goodput_pct"], 99.5)
        self.assertEqual(res["pd_metrics"]["exposed_rdma_ms"], 0.70)
        self.assertEqual(res["pd_metrics"]["gpu_reduction_pct"], 63.6)


if __name__ == "__main__":
    unittest.main()
