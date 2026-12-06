import unittest
from experiments.enterprise_rag_vs_graphrag_lightrag_acl_cdc_indexing_tco_sizer.run import (
    evaluate_rag_vs_graphrag_acl_cdc_sizer,
)


class TestRagVsGraphragAclCdcSizer(unittest.TestCase):
    def test_scoped_lightrag_and_acl_metrics(self) -> None:
        res = evaluate_rag_vs_graphrag_acl_cdc_sizer()
        self.assertEqual(res["Guide_ID"], "#813")
        opt_d = res["Architecture_Comparison"][
            "OptionD_88_12_Hybrid_Plus_Scoped_LightRAG_Plus_Bitset_ACL"
        ]
        self.assertEqual(opt_d["Graph_Token_Reduction_Pct"], 94.2)
        self.assertEqual(opt_d["Cross_ACL_Leak_Pct"], 0.0)
        self.assertEqual(opt_d["MultiHop_Answer_F1_Pct"], 91.6)
        self.assertEqual(opt_d["Total_H200_GPUs"], 14)
        self.assertEqual(opt_d["TCO_Reduction_Pct"], 80.6)


if __name__ == "__main__":
    unittest.main()
