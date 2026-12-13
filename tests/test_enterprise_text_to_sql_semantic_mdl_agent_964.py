import unittest
from experiments.enterprise_text_to_sql_semantic_mdl_agent_964.run import evaluate_text_to_sql_semantic_mdl_964


class TestEnterpriseTextToSqlSemanticMdl964(unittest.TestCase):
    def test_semantic_mdl_accuracy_and_ddl_reduction(self) -> None:
        res = evaluate_text_to_sql_semantic_mdl_964()
        self.assertEqual(res["guide_id"], 964)
        self.assertEqual(res["h5_id"], 579)
        target = res["target_semantic_mdl_subgraph"]
        self.assertAlmostEqual(target["ddl_token_reduction_pct"], 95.0, places=1)
        self.assertAlmostEqual(target["execution_accuracy_pct"], 92.6, places=1)
        self.assertAlmostEqual(target["savings_usd_m"], 2.02, places=2)


if __name__ == "__main__":
    unittest.main()
