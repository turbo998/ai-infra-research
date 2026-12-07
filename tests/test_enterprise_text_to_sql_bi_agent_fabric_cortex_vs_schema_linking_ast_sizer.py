import unittest
from experiments.enterprise_text_to_sql_bi_agent_fabric_cortex_vs_schema_linking_ast_sizer.run import (
    evaluate_enterprise_text_to_sql_bi_agent_sizer,
)


class TestEnterpriseTextToSqlBiAgentSizer(unittest.TestCase):
    def test_enterprise_text_to_sql_metrics(self) -> None:
        res = evaluate_enterprise_text_to_sql_bi_agent_sizer()
        self.assertEqual(res["guide_id"], 864)
        base = res["baseline_raw_ddl_stuffing_llm"]
        tgt = res["target_semantic_mdl_schema_linking_ast_h200"]
        self.assertEqual(base["h200_gpus"], 64)
        self.assertEqual(tgt["total_gpus"], 20)
        self.assertEqual(tgt["execution_accuracy_ex_pct"], 93.8)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.36, places=2)


if __name__ == "__main__":
    unittest.main()
