import unittest
from experiments.enterprise_ai4science_alphafold3_msa_storage_diffusion_gpu_sizer.run import (
    evaluate_ai4science_alphafold3_sizer,
)


class TestEnterpriseAi4ScienceSizer(unittest.TestCase):
    def test_ai4science_metrics(self) -> None:
        res = evaluate_ai4science_alphafold3_sizer()
        self.assertEqual(res["guide_id"], 832)
        base = res["baseline_colocated_jackhmmer"]
        tgt = res["target_disaggregated_mmseqs2"]
        self.assertEqual(base["total_h200_gpus"], 80)
        self.assertEqual(tgt["total_h200_gpus"], 18)
        self.assertGreater(tgt["gpu_mfu_pct"], 88.0)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 4.46, places=2)


if __name__ == "__main__":
    unittest.main()
