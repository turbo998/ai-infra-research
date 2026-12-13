import unittest
from experiments.enterprise_cascade_routing_slm_distillation_flywheel_967.run import evaluate_cascade_routing_distillation_967


class TestEnterpriseCascadeRoutingDistillation967(unittest.TestCase):
    def test_cascade_offload_and_tco_savings(self) -> None:
        res = evaluate_cascade_routing_distillation_967()
        self.assertEqual(res["guide_id"], 967)
        self.assertEqual(res["h5_id"], 582)
        target = res["target_logprob_cascade_flywheel"]
        self.assertAlmostEqual(target["slm_offload_pct"], 72.0, places=1)
        self.assertEqual(target["total_h200_gpus"], 20)
        self.assertAlmostEqual(target["savings_usd_m"], 3.17, places=2)


if __name__ == "__main__":
    unittest.main()
