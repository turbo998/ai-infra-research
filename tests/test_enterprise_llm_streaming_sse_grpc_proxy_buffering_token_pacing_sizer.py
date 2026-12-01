import json
import unittest
from pathlib import Path
from experiments.enterprise_llm_streaming_sse_grpc_proxy_buffering_token_pacing_sizer.run import (
    build_llm_streaming_transport_results,
)


class TestEnterpriseLlmStreamingSseGrpcProxyBufferingTokenPacingSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_llm_streaming_transport_results()
        self.assertEqual(data["deliverable_number"], 696)

        wb = data["workload_baseline"]
        self.assertEqual(wb["tokens_trapped_per_buffer"], 48)
        self.assertEqual(wb["proxy_buffer_induced_itl_stall_ms"], 614.4)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_default_nginx_buffered_python_gw"]
        sb = schemes["scheme_b_unpaced_token_by_token_nobuffer"]
        sc = schemes["scheme_c_envoy_rust_25ms_paced_sse_grpc_recommended"]

        self.assertEqual(sa["client_perceived_p99_itl_ms"], 620.0)
        self.assertEqual(sb["client_perceived_p99_itl_ms"], 48.5)
        self.assertEqual(sc["client_perceived_p99_itl_ms"], 26.4)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 483840)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_llm_streaming_sse_grpc_proxy_buffering_token_pacing_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 696)

        expected_files = [
            "assets/svg/enterprise-llm-streaming-sse-grpc-proxy-buffering-token-pacing-sizer-faq-summary.svg",
            "docs/components/enterprise-llm-streaming-sse-grpc-proxy-buffering-token-pacing-sizer-faq.md",
            "docs/components/enterprise-llm-streaming-sse-grpc-proxy-buffering-token-pacing-sizer-faq.en.md",
            "docs/reports/enterprise-llm-streaming-sse-grpc-proxy-buffering-token-pacing-sizer.html",
            "docs/reports/enterprise-llm-streaming-sse-grpc-proxy-buffering-token-pacing-sizer-cards.html",
            "docs/h5/llm-streaming-sse-grpc-proxy-buffering-token-pacing-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
