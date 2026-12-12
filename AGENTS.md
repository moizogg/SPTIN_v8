# SPTinVisualizer_v8 — Permanent Engineering Rules

These rules govern every module, script, notebook cell, test, and report in `SPTinVisualizer_v8`:

1. **Never modify original input LAS files.** Treat all user-supplied `.las`/`.laz` inputs as strictly read-only.
2. **Preserve every original source point.** Output LAS files must contain 100% of original points (`N = 579,034` for `Sample PCD las.las`) in exact original index order `[0 .. N-1]`.
3. **Never fabricate NIR or other missing sensor channels.** Hard-reject models requiring absent modalities (no zero-filling missing NIR/NDVI/NDWI).
4. **Never fabricate neural predictions.** Synthetic fixtures test deterministic geometry/IO/fusion only; never substitute mock logits for real model inference.
5. **Never generate fake production LAS files.** Do not label a baseline, partial, or synthetic output as `Sample_PCD_las_V8_Production.las`.
6. **Never invent model APIs or checkpoint compatibility.** Verify exact repo branch/commit, checkpoint hashes, feature transforms, and restoration APIs against upstream source before execution.
7. **Never manually bypass official SPT preprocessing.** Execute the verified official Hydra `pre_transform` (`AdjacencyGraph` → `CutPursuitPartition` → `RadiusHorizontalGraph`) verbatim.
8. **Never use approximate nearest-neighbor restoration when an exact official inverse mapping exists.** Use `full_res_semantic_pred()` (`load_full_res_idx=True`) + exact `orig_idx` core-box scatter.
9. **Never delete sparse wires, poles, or isolated returns during preprocessing.** `filters.elm` / `filters.outlier` produce non-destructive `anomaly_flag` masks only.
10. **Never overwrite read-only research documentation.** Treat `docs/` strictly as read-only.
11. **Never claim a notebook cell was executed when it was only generated.** Clearly distinguish static validation, local CPU runs, and actual Colab T4 GPU execution.
12. **Never report model accuracy without valid reference labels.** Zero accuracy claims until Pilot/Validation ground truth exists.
13. **Never claim Colab GPU execution succeeded without actual runtime evidence.** Mark GPU/Colab-only tests `NOT TESTED` until executed on a live GPU runtime.
14. **Never silently suppress exceptions.** Fail loudly with full context, or log explicit specialist fallback/degradation per stage isolation rules.
15. **Never silently discard source LAS dimensions.** Preserve bit-exact attributes and transparently audit and test all PDRF `0–5 → 6–10` field migrations.
16. **Never change approved class mappings without documenting the reason.** Keep DALES `Ground` and `Pole` strictly at parent level (`Terrain surface`, `Support structure`).
17. **Enforce Clean-Slate Isolation.** Never read, copy, import, or reuse legacy v7.1 code, notebooks, checkpoints, or environments from outside `new_sptin/`.
18. **Document Commercial Licensing Gates.** Preserve the DALES commercial legal-clearance restriction; never claim commercial deployment clearance without written rights-holder permission.
