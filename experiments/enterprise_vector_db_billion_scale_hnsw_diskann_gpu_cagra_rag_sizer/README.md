# Reproducible Model: Billion-Scale Vector DB (`HNSW` vs. `GPU CAGRA` vs. `NVMe DiskANN + MIG`) Sizer (#796)

- **Chinese FAQ**: [`../../docs/components/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-faq.md`](../../docs/components/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-faq.md)
- **English FAQ**: [`../../docs/components/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-faq.en.md`](../../docs/components/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-faq.en.md)
- **Interactive H5 Study Lab**: [`../../docs/h5/vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-lab.html`](../../docs/h5/vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-lab.html)
- **Standalone Sizer**: [`../../docs/reports/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer.html`](../../docs/reports/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer.html)
- **7-Card Deck**: [`../../docs/reports/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-cards.html`](../../docs/reports/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-cards.html)

## Reproduce
```bash
python experiments/enterprise_vector_db_billion_scale_hnsw_diskann_gpu_cagra_rag_sizer/run.py
python -m unittest tests/test_enterprise_vector_db_billion_scale_hnsw_diskann_gpu_cagra_rag_sizer.py
```
