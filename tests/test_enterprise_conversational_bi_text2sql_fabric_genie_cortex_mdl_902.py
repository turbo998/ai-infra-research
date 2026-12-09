import unittest
from experiments.enterprise_conversational_bi_text2sql_fabric_genie_cortex_mdl_902.run import evaluate_conversational_bi_902


class TestEnterpriseConversationalBi902(unittest.TestCase):
    def test_conversational_bi_mdl_and_rls(self) -> None:
        res = evaluate_conversational_bi_902()
        self.assertEqual(res["guide_id"], 902)
        self.assertEqual(res["h5_id"], 517)
        target = res["target_governed_mdl_xgrammar_rls"]
        self.assertEqual(target["schema_tokens_per_query"], 1800)
        self.assertEqual(target["rls_leak_rate_pct"], 0.0)
        self.assertAlmostEqual(target["three_year_savings_vs_raw_ddl_usd_m"], 3.70, places=2)


if __name__ == "__main__":
    unittest.main()
