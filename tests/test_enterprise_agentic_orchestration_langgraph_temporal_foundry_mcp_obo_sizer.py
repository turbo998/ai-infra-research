import unittest
from experiments.enterprise_agentic_orchestration_langgraph_temporal_foundry_mcp_obo_sizer.run import (
    evaluate_agentic_orchestration_mcp_obo_sizer,
)


class TestAgenticOrchestrationMcpOboSizer(unittest.TestCase):
    def test_mcp_pruning_and_durable_tco(self) -> None:
        res = evaluate_agentic_orchestration_mcp_obo_sizer()
        self.assertEqual(res["Guide_ID"], "#809")
        opt_d = res["Architecture_Comparison"][
            "OptionD_Durable_Dehydration_Plus_Top8_Pruning_Plus_Entra_OBO"
        ]
        self.assertEqual(opt_d["Schema_Token_Reduction_Pct"], 93.4)
        self.assertEqual(opt_d["Tool_Selection_Accuracy_Pct"], 98.6)
        self.assertEqual(opt_d["LLM_H200_GPUs"], 40)
        self.assertEqual(opt_d["TCO_Reduction_Pct"], 66.4)


if __name__ == "__main__":
    unittest.main()
