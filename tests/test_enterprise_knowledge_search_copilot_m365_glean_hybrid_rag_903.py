import unittest
from experiments.enterprise_knowledge_search_copilot_m365_glean_hybrid_rag_903.run import evaluate_knowledge_copilot_903


class TestEnterpriseKnowledgeCopilot903(unittest.TestCase):
    def test_15_85_hybrid_and_cacheblend(self) -> None:
        res = evaluate_knowledge_copilot_903()
        self.assertEqual(res["guide_id"], 903)
        self.assertEqual(res["h5_id"], 518)
        target = res["target_15_85_hybrid_cacheblend"]
        self.assertEqual(target["revoked_doc_leak_pct"], 0.0)
        self.assertAlmostEqual(target["three_year_savings_vs_all_saas_usd_m"], 9.50, places=2)


if __name__ == "__main__":
    unittest.main()
