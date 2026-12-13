# Experiment `#962`: Enterprise Offline Batch Inference & Synthetic Data Factory (`Batch API` vs. `Ray Data + Global Prefix Sorting`) Sizer

Reproducible analytical model for `#962` (`#577` H5 Lab): evaluates sorting daily `16M`-row batch tables by `(template_id, doc_id)` before inference (`14.0% → 86.0%` prefix cache hit, `3.40×` throughput boost to `9,690 tok/s/GPU`) and borrowing `32` idle online serving GPUs overnight (`6.5h` duration), eliminating all `48` dedicated batch GPUs (`-$3.34M / -96.5%` 3-year savings).

```powershell
python experiments\enterprise_offline_batch_prefix_sorting_factory_962\run.py
python -m unittest tests\test_enterprise_offline_batch_prefix_sorting_factory_962.py
```
