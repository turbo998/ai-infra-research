import unittest
from experiments.enterprise_ecommerce_search_recsys_shopping_agent_vertex_aws_sizer.run import run_model


class TestEnterpriseEcommerceSearchShoppingAgentSizer(unittest.TestCase):
    def test_ecommerce_funnel_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 711)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["price_stock_hallucination_pct"], 0.0)
        self.assertEqual(hybrid["conversion_rate_lift_pct"], 18.4)
        self.assertEqual(res["sizing_summary"]["three_year_savings_pct"], 71.5)


if __name__ == "__main__":
    unittest.main()
