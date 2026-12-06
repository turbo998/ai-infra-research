# Experiment #824: Enterprise Legacy Code Modernization Factory Sizer

Reproduces the quantitative metrics for Guide `#824` (`enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer-faq.md`):
- **Joern PDG Leaf-to-Root Slicing (`350-LOC` units, `22%` dead-code pruning) + `GnuCOBOL/JVM6` vs `Java 21` Differential Fuzzing (`1,000` vectors/slice)**: Lifts functional equivalence from `38.0%` to **`96.8%` (`+58.8 pts`)** with `0.0%` `COMP-3` decimal drift.
- **Schedule & Fleet (`15M LOC`)**: Compresses timeline from `30.0` to **`7.5` months (`4.0×` faster)** and cuts dedicated GPUs from `96× H200` (`$6.91M`) to **`24× H200` (`$1.73M`)**, saving **`$5.18M`** in GPU TCO (`$19.85M` total program savings).
