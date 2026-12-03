# `#741` Enterprise PD Disaggregation Layer-Wise KV Overlap & Asymmetric Parallelism Sizer

Reproducible analytical model comparing Colocated Chunked Prefill (`88× H200`), `vLLM V1 + LMCache` (`52× H200`), `TensorRT-LLM + NVIDIA Dynamo` (`44× H200`), and `SGLang / Dynamo + Mooncake` Asymmetric PD with `DeepSeek MLA` 88% layer-wise RDMA overlap and native `MTP` (`32× H200`, saving `$3,653,664 / -63.6%` over 3 years).
