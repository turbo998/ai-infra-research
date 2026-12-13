# Experiment `#974`: Enterprise Structured Output & Zero-Overhead Constrained Decoding (`XGrammar` vs. `llguidance` vs. `Outlines`) Sizer

Reproducible analytical model for `#974` (`#589` H5 Lab): evaluates replacing prompt-only JSON retry loops (`81.5%` first-pass validity, `18.5%` retry waste, `32× H200 = $2.30M`) with `XGrammar / llguidance` byte-level pushdown automaton masking (`< 2 ms` schema compile, `< 0.04 ms/tok` overlapped mask overhead, `100.0%` valid JSON) and Jump-Forward key auto-fill (`9.8 ms/tok` effective TPOT, `1.22×` faster), shrinking the fleet to `24× H200 ($1.73M, saving -$0.58M / -25.0%)`.

```powershell
python experiments\enterprise_structured_output_xgrammar_llguidance_974\run.py
python -m unittest tests\test_enterprise_structured_output_xgrammar_llguidance_974.py
```
