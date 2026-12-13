import unittest
from experiments.enterprise_genai_observability_otel_langfuse_finops_954.run import evaluate_genai_observability_finops_954


class TestEnterpriseGenaiObservabilityFinops954(unittest.TestCase):
    def test_langfuse_clickhouse_and_wcu_savings(self) -> None:
        res = evaluate_genai_observability_finops_954()
        self.assertEqual(res["guide_id"], 954)
        self.assertEqual(res["h5_id"], 569)
        target = res["target_otel_langfuse_wcu"]
        self.assertAlmostEqual(target["observability_cost_reduction_pct"], 91.2, places=1)
        self.assertEqual(target["reclaimed_h200_gpus"], 20)
        self.assertAlmostEqual(target["savings_usd_m"], 2.25, places=2)


if __name__ == "__main__":
    unittest.main()
