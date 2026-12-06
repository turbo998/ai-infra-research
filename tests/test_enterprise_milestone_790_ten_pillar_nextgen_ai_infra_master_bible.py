import unittest
from experiments.enterprise_milestone_790_ten_pillar_nextgen_ai_infra_master_bible.run import run_model


class TestEnterpriseMilestone790TenPillarBible(unittest.TestCase):
    def test_milestone_790_405h5_and_full_stack_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["repository_milestone"]["total_bilingual_guides"], 792)
        self.assertEqual(res["repository_milestone"]["total_h5_labs"], 405)
        self.assertEqual(res["ten_pillar_factory"]["legacy_h200_gpus"], 464)
        self.assertEqual(res["ten_pillar_factory"]["nextgen_total_gpus"], 128)
        self.assertAlmostEqual(res["ten_pillar_factory"]["gpu_reduction_pct"], 72.4, places=1)
        self.assertEqual(res["tco_3yr"]["savings_vs_legacy_usd"], 36_907_000.0)


if __name__ == "__main__":
    unittest.main()
