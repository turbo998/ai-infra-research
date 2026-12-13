import unittest
from experiments.enterprise_multitenant_maas_slora_mig_dvtc_finops_927.run import evaluate_multitenant_maas_slora_927


class TestEnterpriseMultitenantMaasSlora927(unittest.TestCase):
    def test_slora_and_mig_maas_metrics(self) -> None:
        res = evaluate_multitenant_maas_slora_927()
        self.assertEqual(res["guide_id"], 927)
        self.assertEqual(res["h5_id"], 542)
        target = res["target_slora_mig_dvtc_maas"]
        self.assertEqual(target["required_h200_gpus"], 36)
        self.assertEqual(target["weight_vram_reduction_pct"], 93.0)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 7.78, places=2)


if __name__ == "__main__":
    unittest.main()
