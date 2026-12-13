import unittest
from experiments.enterprise_llm_benchmarking_aiperf_guidellm_poisson_goodput_pareto_929.run import evaluate_llm_benchmarking_pareto_929


class TestEnterpriseLlmBenchmarkingPareto929(unittest.TestCase):
    def test_benchmarking_pareto_metrics(self) -> None:
        res = evaluate_llm_benchmarking_pareto_929()
        self.assertEqual(res["guide_id"], 929)
        self.assertEqual(res["h5_id"], 544)
        target = res["target_aiperf_guidellm_pareto"]
        self.assertEqual(target["production_goodput_sla_pct"], 99.6)
        self.assertEqual(target["rightsized_h200_gpus"], 28)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 2.59, places=2)


if __name__ == "__main__":
    unittest.main()
