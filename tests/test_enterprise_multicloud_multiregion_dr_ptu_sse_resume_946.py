import unittest
from experiments.enterprise_multicloud_multiregion_dr_ptu_sse_resume_946.run import evaluate_multicloud_multiregion_dr_946


class TestEnterpriseMulticloudMultiregionDr946(unittest.TestCase):
    def test_follow_the_sun_dr_and_sse_resume(self) -> None:
        res = evaluate_multicloud_multiregion_dr_946()
        self.assertEqual(res["guide_id"], 946)
        self.assertEqual(res["h5_id"], 561)
        target = res["target_follow_the_sun_dr"]
        self.assertEqual(target["total_h200_gpus"], 76)
        self.assertEqual(target["mid_stream_drop_pct"], 0.0)
        self.assertAlmostEqual(target["savings_usd_m"], 3.75, places=2)


if __name__ == "__main__":
    unittest.main()
