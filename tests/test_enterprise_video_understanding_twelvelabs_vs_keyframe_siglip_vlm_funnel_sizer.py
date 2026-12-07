import unittest
from experiments.enterprise_video_understanding_twelvelabs_vs_keyframe_siglip_vlm_funnel_sizer.run import (
    evaluate_enterprise_video_understanding_sizer,
)


class TestEnterpriseVideoUnderstandingSizer(unittest.TestCase):
    def test_enterprise_video_understanding_metrics(self) -> None:
        res = evaluate_enterprise_video_understanding_sizer()
        self.assertEqual(res["guide_id"], 873)
        base = res["baseline_uniform_1fps_full_vlm"]
        tgt = res["target_three_stage_keyframe_siglip_vlm_funnel"]
        self.assertEqual(base["h200_gpus"], 112)
        self.assertEqual(tgt["total_gpus"], 24)
        self.assertEqual(tgt["visual_token_reduction_pct"], 94.8)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 6.71, places=2)


if __name__ == "__main__":
    unittest.main()
