import unittest
from experiments.enterprise_milestone_785_nextgen_nvl72_dynamo_gateway_roce_bible.run import run_model


class TestEnterpriseMilestone785NextGenBible(unittest.TestCase):
    def test_milestone_785_400h5_and_four_pillar_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["repository_milestone"]["total_bilingual_guides"], 787)
        self.assertEqual(res["repository_milestone"]["total_h5_labs"], 400)
        self.assertEqual(res["four_pillar_nextgen_factory"]["legacy_h200_gpus"], 320)
        self.assertEqual(res["four_pillar_nextgen_factory"]["nvl72_gpus"], 72)
        self.assertAlmostEqual(res["four_pillar_nextgen_factory"]["p99_itl_ms"], 6.8, places=1)
        self.assertEqual(res["tco_3yr"]["savings_vs_legacy_usd"], 22_807_000.0)


if __name__ == "__main__":
    unittest.main()
