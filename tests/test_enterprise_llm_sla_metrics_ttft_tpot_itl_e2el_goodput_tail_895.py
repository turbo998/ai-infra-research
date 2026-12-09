import unittest
from experiments.enterprise_llm_sla_metrics_ttft_tpot_itl_e2el_goodput_tail_895.run import evaluate_llm_sla_metrics_895


class TestEnterpriseLlmSlaMetrics895(unittest.TestCase):
    def test_sla_metrics_and_goodput(self) -> None:
        res = evaluate_llm_sla_metrics_895()
        self.assertEqual(res["guide_id"], 895)
        self.assertEqual(res["h5_id"], 510)
        target = res["target_full_stack_remediation"]
        self.assertLessEqual(target["client_p99_itl_ms"], 15.0)
        self.assertGreaterEqual(target["goodput_pct"], 99.0)
        self.assertEqual(target["fleet_h200_gpus"], 32)


if __name__ == "__main__":
    unittest.main()
