import unittest
from experiments.enterprise_ai_datacenter_dlc_cooling_lpo_optics_pue_958.run import evaluate_dlc_cooling_lpo_optics_958


class TestEnterpriseAiDatacenterDlcCoolingLpoOptics958(unittest.TestCase):
    def test_dlc_pue_and_optics_savings(self) -> None:
        res = evaluate_dlc_cooling_lpo_optics_958()
        self.assertEqual(res["guide_id"], 958)
        self.assertEqual(res["h5_id"], 573)
        target = res["target_dlc_dac_lpo"]
        self.assertAlmostEqual(target["pue"], 1.12, places=2)
        self.assertEqual(target["optimized_h200_gpus"], 448)
        self.assertAlmostEqual(target["savings_usd_m"], 4.82, places=2)


if __name__ == "__main__":
    unittest.main()
