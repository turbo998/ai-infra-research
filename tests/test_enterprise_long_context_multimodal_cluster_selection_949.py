import unittest
from experiments.enterprise_long_context_multimodal_cluster_selection_949.run import evaluate_long_context_multimodal_cluster_949


class TestEnterpriseLongContextMultimodalCluster949(unittest.TestCase):
    def test_epd_multimodal_cluster_metrics(self) -> None:
        res = evaluate_long_context_multimodal_cluster_949()
        self.assertEqual(res["guide_id"], 949)
        self.assertEqual(res["h5_id"], 564)
        target = res["target_heterogeneous_epd_cluster"]
        self.assertEqual(target["total_gpus"], 32)
        self.assertEqual(target["l2_ddr5_restore_ttft_ms"], 48.0)
        self.assertAlmostEqual(target["savings_usd_m"], 4.22, places=2)


if __name__ == "__main__":
    unittest.main()
