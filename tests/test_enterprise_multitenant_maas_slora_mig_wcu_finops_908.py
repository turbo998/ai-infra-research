import unittest
from experiments.enterprise_multitenant_maas_slora_mig_wcu_finops_908.run import evaluate_multitenant_maas_908


class TestEnterpriseMultitenantMaas908(unittest.TestCase):
    def test_slora_mig_and_wcu_savings(self) -> None:
        res = evaluate_multitenant_maas_908()
        self.assertEqual(res["guide_id"], 908)
        self.assertEqual(res["h5_id"], 523)
        target = res["target_slora_mig_wcu_pool"]
        self.assertEqual(target["adapter_hot_swap_ms"], 2.4)
        self.assertEqual(target["total_h200_gpus"], 36)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 7.78, places=2)


if __name__ == "__main__":
    unittest.main()
