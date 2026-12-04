import unittest
from experiments.enterprise_multitenant_maas_slora_mig_wcu_tidal_finops_sizer.run import run_model


class TestEnterpriseMultiTenantMaaSSizer754(unittest.TestCase):
    def test_multitenant_maas_754(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 754)
        best = res["models"][-1]
        self.assertEqual(best["h200_gpus"], 40)
        self.assertEqual(best["p0_sla_goodput_pct"], 99.7)
        self.assertEqual(res["summary"]["gpu_reduction_vs_silos_pct"], 75.0)
        self.assertEqual(res["summary"]["three_year_savings_vs_silos_usd"], 7_829_280)


if __name__ == "__main__":
    unittest.main()
