import unittest
from experiments.enterprise_genai_observability_otel_dcgm_token_finops_chargeback_sizer.run import (
    evaluate_genai_observability_finops_sizer,
)


class TestGenaiObservabilityFinopsSizer(unittest.TestCase):
    def test_observability_and_finops_savings(self) -> None:
        res = evaluate_genai_observability_finops_sizer()
        self.assertEqual(res["Guide_ID"], "#814")
        opt_d = res["Governance_Comparison"][
            "OptionD_ClickHouse_OTel_Plus_Weighted_FinOps_Plus_Night_Judge"
        ]
        self.assertEqual(opt_d["APM_Savings_Pct"], 88.2)
        self.assertEqual(opt_d["Reclaimed_H200_GPUs"], 86)
        self.assertEqual(opt_d["Savings_vs_SaaS_SyncJudge_USD_M"], 7.662)
        self.assertEqual(opt_d["Savings_vs_SaaS_SyncJudge_Pct"], 88.6)


if __name__ == "__main__":
    unittest.main()
