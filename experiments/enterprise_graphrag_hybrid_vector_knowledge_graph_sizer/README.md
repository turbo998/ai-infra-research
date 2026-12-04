# Experiment `#777`: Enterprise GraphRAG & Hybrid Vector-Graph Knowledge Platform Sizer

Reproducible capacity & 3-year TCO model across `10M` enterprise documents (`5B` tokens, `200 QPS` online) comparing **Pure Vector RAG (`46.2%` multi-hop accuracy)**, **Naive Full-LLM `GraphRAG` (`$140K/build`, `4,800ms` Map-Reduce, `72× H200`, `$5.76M` 3-yr TCO)**, and **Ontology-Bound `8× L40S` (`GLiNER + 7B-FP8`) + `NebulaGraph/Neo4j` 2-Hop PPR + `16× H200` Hybrid Router (`93.8%` accuracy, `$12K/build`, `680ms` latency, `$1.48M` 3-yr TCO)**.

## Run

```bash
python experiments/enterprise_graphrag_hybrid_vector_knowledge_graph_sizer/run.py
```
