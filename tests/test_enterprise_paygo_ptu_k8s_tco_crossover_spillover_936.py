import unittest
from experiments.enterprise_paygo_ptu_k8s_tco_crossover_spillover_936.run import evaluate_paygo_ptu_k8s_crossover_936


class TestEnterprisePaygoPtuK8sCrossover936(unittest.TestCase):
    def test_tco_crossovers_and_p80_spillover(self) -> None:
        res = evaluate_paygo_ptu_k8s_crossover_936()
        self.assertEqual(res["guide_id"], 936)
        self.assertEqual(res["h5_id"], 551)
        target = res["target_p80_hybrid_spillover"]
        self.assertEqual(target["baseload_h200_gpus"], 24)
        self.assertAlmostEqual(target["baseload_token_volume_share_pct"] + target["spillover_token_volume_share_pct"], 100.0, places=1)
        self.assertAlmostEqual(target["savings_vs_paygo_usd_m"], 4.20, places=2)


if __name__ == "__main__":
    unittest.main()
