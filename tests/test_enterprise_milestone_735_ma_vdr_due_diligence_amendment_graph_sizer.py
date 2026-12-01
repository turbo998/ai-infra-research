import unittest
from experiments.enterprise_milestone_735_ma_vdr_due_diligence_amendment_graph_sizer.run import run_model


class TestEnterpriseMilestone735MaVdrDueDiligenceSizer(unittest.TestCase):
    def test_vdr_amendment_recall_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 735)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["cross_amendment_contradiction_recall_pct"], 98.2)
        self.assertEqual(hybrid["ungrounded_clause_citation_pct"], 0.0)
        self.assertEqual(res["vdr_metrics"]["diligence_time_reduction_pct"], 92.9)
        self.assertEqual(res["vdr_metrics"]["three_year_savings_pct"], 81.2)


if __name__ == "__main__":
    unittest.main()
