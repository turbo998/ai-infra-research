import unittest
from experiments.enterprise_embodied_ai_vla_world_model_isaac_sim_inference_sizer.run import (
    evaluate_embodied_ai_vla_sizer,
)


class TestEnterpriseEmbodiedAiVlaSizer(unittest.TestCase):
    def test_embodied_vla_metrics(self) -> None:
        res = evaluate_embodied_ai_vla_sizer()
        self.assertEqual(res["guide_id"], 831)
        base = res["baseline_monolithic_vla"]
        tgt = res["target_dual_system_isaac"]
        self.assertEqual(base["central_h200_gpus"], 96)
        self.assertEqual(tgt["central_h200_gpus"], 24)
        self.assertEqual(tgt["system1_onboard_hz"], 100.0)
        self.assertAlmostEqual(tgt["three_year_gpu_savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
