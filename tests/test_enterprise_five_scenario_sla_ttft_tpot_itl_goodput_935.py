import unittest
from experiments.enterprise_five_scenario_sla_ttft_tpot_itl_goodput_935.run import evaluate_five_scenario_sla_935


class TestEnterpriseFiveScenarioSla935(unittest.TestCase):
    def test_five_scenario_sla_and_tail_governance(self) -> None:
        res = evaluate_five_scenario_sla_935()
        self.assertEqual(res["guide_id"], 935)
        self.assertEqual(res["h5_id"], 550)
        target = res["target_four_layer_tail_governance"]
        self.assertAlmostEqual(target["client_p99_itl_ms"], 12.8, places=1)
        self.assertAlmostEqual(target["goodput_pct"], 99.6, places=1)
        self.assertAlmostEqual(target["savings_usd_m"], 3.46, places=2)


if __name__ == "__main__":
    unittest.main()
