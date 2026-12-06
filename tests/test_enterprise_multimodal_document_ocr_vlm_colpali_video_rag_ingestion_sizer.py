import unittest
from experiments.enterprise_multimodal_document_ocr_vlm_colpali_video_rag_ingestion_sizer.run import (
    evaluate_multimodal_doc_and_video_rag_sizer,
)


class TestMultimodalDocAndVideoRagSizer(unittest.TestCase):
    def test_multimodal_and_video_metrics(self) -> None:
        res = evaluate_multimodal_doc_and_video_rag_sizer()
        self.assertEqual(res["Guide_ID"], "#804")
        opt_d = res["Pipeline_Comparison"]["OptionD_3Tier_Router_ColPali_Plus_pHash_Video"]
        self.assertEqual(opt_d["Weighted_Mean_Page_Latency_ms"], 78.0)
        self.assertEqual(opt_d["Video_Frame_Reduction_Pct"], 92.8)
        self.assertEqual(opt_d["Total_H200_GPUs"], 20)
        self.assertEqual(opt_d["Three_Year_Savings_USD_M"], 10.71)


if __name__ == "__main__":
    unittest.main()
