# Experiment `#941`: Enterprise Speculative Decoding (`DeepSeek Native MTP` vs. `EAGLE-3` vs. `0GB PLD`) & Acceptance $\alpha$ Sizer

Reproducible analytical model for `#941` (`#556` H5 Lab): evaluates $\mathbb{E}[\tau] = \frac{1-\alpha^{K+1}}{1-\alpha}$ across `PLD` ($\alpha=0.84$), `MTP` ($\alpha=0.81$), and `EAGLE-3` ($\alpha=0.78$), cutting `TPOT` from `14.2 ms` to `5.8 ms` (`2.45×`), shrinking Little's Law active KV concurrency by `-59.1%`, and compressing a `450 QPS` fleet from `64 → 28× H200` (`-$2.59M`).

```powershell
python experiments\enterprise_speculative_decoding_mtp_eagle3_pld_alpha_941\run.py
python -m unittest tests\test_enterprise_speculative_decoding_mtp_eagle3_pld_alpha_941.py
```
