# Experiment `#706`: Enterprise AI-Native SDLC Platform Selection for `3,000` Engineers (`GitHub Copilot` vs. `Cursor/Windsurf` vs. `GitLab Duo` vs. `85/15 Hybrid Intranet FIM/Test + Frontier PR/SWE`) & 3-Year TCO Sizer

Reproducible analytical model evaluating code completion (`FIM`), AST/SCIP repository RAG, automated PR review, and unit-test generation across `3,000` software engineers (`12,000` PRs/mo).

## Run & Verify

```bash
python experiments/enterprise_ai_native_sdlc_copilot_cursor_gitlab_hybrid_fim_pr_sizer/run.py
python -m unittest tests/test_enterprise_ai_native_sdlc_copilot_cursor_gitlab_hybrid_fim_pr_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **85 / 15 Hybrid Dual-Track SDLC (`Scheme C`)**: Offloads `85%` of high-frequency, low-latency volume (`68 ms` `P95` inline FIM on `8× L40S` + `Tree-sitter AST/SCIP` repo chat, fast-apply, and unit-test scaffolding on `16× H200`) to the enterprise intranet while routing the `15%` deep architecture/security PR reviews and hard multi-file SWE tasks to Frontier Cloud models.
- **3-Year TCO Savings & Velocity**: Cuts 3-year TCO by **`-68.65%` (`$10,152,000 → $3,182,400`, saving `$6,969,600`)** while lifting PR defect catch rate to **`91.2%`** and developer PR throughput by **`+31.4%`**.
