import unittest
from experiments.enterprise_text2sql_semantic_layer_mdl_schema_linking_execution_agent_sizer.run import (
    evaluate_text2sql_semantic_layer_sizer,
)


class TestEnterpriseText2SqlSemanticLayerSizer(unittest.TestCase):
    def test_text2sql_metrics(self) -> None:
        res = evaluate_text2sql_semantic_layer_sizer()
        self.assertEqual(res["guide_id"], 819)
        base = res["baseline_raw_ddl"]
        tgt = res["target_semantic_mdl"]
        self.assertEqual(base["total_h200_gpus"], 64)
        self.assertEqual(tgt["total_h200_gpus"], 10)
        self.assertEqual(tgt["schema_prompt_tokens"], 2400)
        self.assertGreater(tgt["execution_accuracy_pct"], 94.0)
        self.assertEqual(tgt["runaway_scan_incident_pct"], 0.0)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 4.66, places=2)


if __name__ == "__main__":
    unittest.main()
