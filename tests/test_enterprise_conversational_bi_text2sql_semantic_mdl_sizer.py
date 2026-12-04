import unittest
from experiments.enterprise_conversational_bi_text2sql_semantic_mdl_sizer.run import run_model


class TestEnterpriseConversationalBIText2SQLSizer761(unittest.TestCase):
    def test_conversational_bi_text2sql_761(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 761)
        best = res["options"][-1]
        self.assertEqual(best["l40s_gpus"], 2)
        self.assertEqual(best["h200_gpus"], 12)
        self.assertEqual(best["sql_accuracy_pct"], 95.4)
        self.assertEqual(res["summary"]["three_year_savings_vs_cloud_bi_pct"], 81.2)


if __name__ == "__main__":
    unittest.main()
