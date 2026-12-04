import unittest
from experiments.enterprise_dense_70b_405b_vs_moe_235b_671b_parallelism_sizer.run import run_model


class TestEnterpriseDenseVsMoEParallelismSizer746(unittest.TestCase):
    def test_dense_vs_moe_sizer_746(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 746)
        self.assertEqual(res["summary"]["flagship_moe_vs_405b_gpu_reduction_pct"], 62.5)
        self.assertEqual(res["summary"]["flagship_moe_vs_405b_3yr_savings_usd"], 3_914_640)
        self.assertEqual(res["options"][-1]["h200_gpus"], 36)
        self.assertEqual(res["options"][3]["p99_tpot_ms"], 9.2)


if __name__ == "__main__":
    unittest.main()
