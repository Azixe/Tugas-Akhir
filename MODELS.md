# Model Artifacts — Provenance & Checksums

> Single source of truth for *which model file is which*. Updated 2026-10-10.
> Verify any file with: `sha256sum <path>` (WSL) or `Get-FileHash <path>` (PowerShell).

## Deployed in the extension

All three deployed models use the **full dataset** (no undersampling). 2026-09-27: XGBoost switched from the undersampled to the full-dataset variant; 2026-09-29: CatBoost was added as the third model (v3.4), trained on RF's raw features. All models follow the same selection rationale — the full variants cut false positives sharply (RF 61→1 FP, XGB 245→88 FP), which matters most for user trust.

| Artifact | Variant | Features | Origin | Size | SHA-256 | Paired files |
|---|---|---|---|---|---|---|
| `phishingdetectorExt/phishing_rf.onnx` | RF — **no undersampling** | 1509 (1500 TF-IDF + 9 struct) | Local retrain, 2026-09-20 (`sampling_results/rf_full.pkl`) | 730 KB | `625c9333151667c478a59dccf66095e69338996033627d85bb493b596ac95135` | `phishingdetectorExt/tfidf_data.json` (`594309360bc559b63d7ec78585f4ac111898be9f991f2bf334a200b630a32c7d`) |
| `phishingdetectorExt/phishing_xgb.onnx` | XGB — **full dataset** (no undersampling) | 149 (PCA of 177) | Local retrain, 2026-09-20 (`sampling_results/xgb_full.pkl`) | 1,291 KB | `4efd7ead699770a04423bd436464b070365980b83f2a36a9608dd7c781b2c702` | `tfidf_data_xgb.json` (`7885a6b1c2bc516b2f77c29a12054da13d5daceb92efb87bce75d13d61949094`), `xgb_preprocessing.json` (`54e37c7fdac56ed7cf462c2b2363c2e9b4820992dbf67b4e919eba85db95c289`) |

Extension version **3.4** (`manifest.json`; 3.3 = full-dataset XGBoost; 3.2 = UI/navigation fixes; 3.1 = model refresh; 3.4 = CatBoost added). Previous deployed files (for reference): RF `0a8f995b…` (901 KB, Gen-3 non-undersampled, pkl lost); XGB `daa8c8d4…` (1,253 KB, undersampled, deployed 20–27 Sep 2026); XGB `1c1965eb…` (1,277 KB, Colab-tuned undersampled).

## Third model — CatBoost (deployed in extension v3.4, 2026-09-29)

Trained by `Catboost/train_catboost.py` under the shared protocol in `sampling.py` (common stratified 80/20 split, seed 42, same 90,036-URL test set) on the **same raw 1509 features as the deployed RF** (1500 word-level TF-IDF + 9 structural). Deployed configuration: **300 iterations**, depth 6, lr 0.1, Logloss — chosen by the size/accuracy trade-off in `sampling_results/catboost_tradeoff.md` (metrics plateau after ~300 iterations while the ONNX export grows 2.4× by 700).

| Artifact | Variant | Train size | Size | SHA-256 |
|---|---|---|---:|---|
| `phishingdetectorExt/phishing_catboost.onnx` | CatBoost full (deployed, 300 iters) | 360,140 | 1,618 KB | `791a503e724264264e2bfa1f2da84c66ff1f06a3d6f8bcce6def9a2c68d977b5` |
| `cb_full.pkl` | CatBoost full (joblib artifacts dict) | 360,140 | 7,190 KB | `8b6a6684f2c765e19f9eabc7d3dd05871d81f2164b98692f79092c380fab9d9f` |
| `cb_under.pkl` | CatBoost undersampled (1:1) | 167,100 | 4,030 KB | `c75eb60315c8c5aaeb8ffd8954569f49ebefff7d745caa2e4c40f0638507bb51` |
| `cb_under.onnx` | ONNX of the undersampled variant | — | 1,623 KB | `66bce3637d977420b075819c4ad320df7ff9449f136394a2ab111cd67077ceff` |

Test-set metrics (`catboost_metrics.json`): full acc 99.59% / prec 99.90% / recall 98.35% / F1 99.12% / FPR 0.030% (21 FP); undersampled acc 99.57% / prec 99.55% / recall 98.60% / F1 99.07% / FPR 0.136% (94 FP).

Higher-capacity variants kept for the trade-off analysis (700 iterations): `cb_full_700iter.onnx` (3,815 KB, `b6fd2a63a0b7ba364dc7322256d2b9c6a9edbd7db355a396a5d91ae28bc4cf0c`) and `cb_under_700iter.onnx` (3,821 KB, `13c94b7d95a12ca4526361ce322213ab3507c44699ebd227cd6d6acb26993511`).

Portability notes:
- CatBoost's native ONNX export emits probabilities as `seq(map(int64, float))`; `Catboost/fix_onnx_output.py` strips the `ZipMap` node and exposes the flat `[N, 2]` float tensor (input `features`) so plain-tensor consumers and `onnxruntime-web` work unchanged. Verified native ↔ ONNX: **100% label agreement, max |Δp| ≈ 1e-7** on 300 test URLs.
- The pkl is an artifacts dict `{model, feature_extractor, params, variant, n_train}`; `benchmark_sampling.py` knows how to load/predict with it (six-variant report).

## RF variants & history (`rf_models/`)

| Artifact | Variant | Notes | Size | SHA-256 |
|---|---|---|---|---|
| `phishing_optimized.pkl` | RF — **undersampled** (Gen 3) | Output of `hybrid/train_hybrid_model_v2.py` (default; script removed 2026-12-05, in git history). Apr 12 2026 | 4.2 MB | `87250b42c266c8c63a3ea0ca9911479df0445cce026189a75a44276fa9da9e11` |
| `phishing_rf3.onnx` | ONNX of the undersampled RF | Exported Apr 12 2026 from `phishing_optimized.pkl`. Pairs with root `tfidf_data.json` | 670 KB | `4313d8bfd93882d2bfb86715948103974b102a829f851fc970a7be6a22f056ed` |
| `phishing_rf1.onnx` | RF — older generation | Pre-undersampling generation (same size class as deployed model) | 901 KB | `53cc8400650da07c2742ff0ce7fb441224daa22d06d7a5f66fbe14cebf24fc18` |
| `phishing_rf2.onnx` | RF — older generation | Same generation as rf1 | 901 KB | `c41951ea7c0849cf74dcf32958752fcfa62182b9c9e4273bf7ffc272560c06b8` |
| `phishing_hybrid_model.pkl` | RF — Gen 2 (legacy) | TF-IDF (5000) + 7 structural features | 61.5 MB | `7419fa3dde6313e14b94bc92b5e1842f2905fb49ea1e4c8a9bd754fb1387c6e9` |
| `phishing_detector_model.pkl` | RF — Gen 1 (legacy) | TF-IDF only, unlimited vocab | 242 MB | `a43368ae867dc020a1945c0c55d2178310d2d02772bdee4cd4e0f3bd8d649d5b` |

Root `tfidf_data.json` (`4f9cf4bd4c48e0d013171bc9959ad46cd3cf7afb8f09c6505138f611ca7213cf`) pairs with the **undersampled** RF export (`phishing_optimized.pkl` → `phishing_rf3.onnx`). Re-exporting the undersampled pkl reproduces this file byte-for-byte.

## XGBoost (`Xgboost/`)

| Artifact | Variant | Notes | Size | SHA-256 |
|---|---|---|---|---|
| `phishing_xgb_pipeline.pkl` | XGB — undersampled | Full artifact dict (model + scaler + selector + PCA + feature extractor). Colab, Apr 18 2026 | 767 KB | `8e751bb79bdbf5b9d50ccb02edceaf5016482ba1b6b45fe3d46f719c071bb601` |
| `phishing_xgb_model.pkl` | XGB — undersampled | Classifier only | 577 KB | `120ee8bfb06080b5d8a8c59017ba1349c7779c4932c13e063c0b1ce8d4bb5523` |
| `phishing_xgb.onnx` | ONNX of the above (undersampled) | **NOT the deployed file** — deployed is the full-dataset export (`4efd7ead…`, 1,291 KB) | 1,277 KB | `1c1965eb9da03ee459d3657b9a349764a7dcda1ac8658d88d9e31d7f8dc863d7` |

## Sampling study (`sampling_results/`)

Trained by `benchmark_sampling.py` (2026-09-20) with the shared protocol in `sampling.py` (stratified 80/20, seed 42; all models evaluated on the same 90,036-URL test set). Local Anaconda environment (numpy 1.23.5 / sklearn 1.2.1 / xgboost 3.0.2) — every pkl loads locally. The `.pkl` files are gitignored; regenerate with `python benchmark_sampling.py --force-retrain` (~8 min).

| Artifact | Variant | Train size | Size | SHA-256 |
|---|---|---:|---:|---|
| `rf_under.pkl` | RF undersampled | 167,100 | 4,320 KB | `a02778667932b90abfa74c23b01c798714d3d0255bc88e46eead3d8ad882d507` |
| `rf_full.pkl` | RF full dataset | 360,140 | 7,529 KB | `d328efeba8d91e595fbfa53bbad167bc6047685dcd0a3cbec86526e816a120ad` |
| `xgb_under.pkl` | XGB undersampled (fixed tuned params) | 167,100 | 4,672 KB | `9884a1a7c9ff04375e74b5030ed5fea3ce0a3b2ebf136d809a647257e63ff232` |
| `xgb_full.pkl` | XGB full dataset (fixed tuned params) | 360,140 | 7,830 KB | `5963d843d16beaa69b11c700ce19f87160a4089a073465d223b35776603fb911` |

Results: `sampling_results/sampling_report.md` (metrics JSON + CSV alongside).

ONNX exports (local, `export_to_web.py` / `export_xgb_onnx.py`; gitignored, regenerable):

| Export | Files | SHA-256 |
|---|---|---|
| RF undersampled | `rf_under.onnx` (638 KB) + `rf_under_tfidf.json` | `a74ece21937d1ee81021e749911beb904874a9491242acb8da8b6c1e96151e06`, `cf5bdc5303de09c8412a3a23530b172a34cfe08bbb39715e8760eefaa055e7da` |
| RF full | `rf_full.onnx` (730 KB) + `rf_full_tfidf.json` | `625c9333151667c478a59dccf66095e69338996033627d85bb493b596ac95135`, `594309360bc559b63d7ec78585f4ac111898be9f991f2bf334a200b630a32c7d` |
| XGB undersampled | `xgb_under.onnx` (1,253 KB) + `xgb_under_preprocessing.json` (654 KB) + `xgb_under_tfidf.json` | `daa8c8d49a200ac3061720f052cc82788b753b3b4fd07f20e8f6e605f105f21f`, `9a87f5a92e9d31fd8b3b1271f9706ed459327394de3866eb83329a9391e9eeba`, `57f715b79a084bd37588ea11e0e05d11c73b8efb4d65dd714f21a519ce878faf` |
| XGB full | `xgb_full.onnx` (1,291 KB) + `xgb_full_preprocessing.json` (655 KB) + `xgb_full_tfidf.json` | `4efd7ead699770a04423bd436464b070365980b83f2a36a9608dd7c781b2c702`, `54e37c7fdac56ed7cf462c2b2363c2e9b4820992dbf67b4e919eba85db95c289`, `7885a6b1c2bc516b2f77c29a12054da13d5daceb92efb87bce75d13d61949094` |

Benchmark outputs: `benchmark_pkl_vs_onnx_under.md` (PKL vs ONNX on the undersampled pair, common 90,036-URL test set).

## Regenerating

The deployed RF and XGBoost pickles come from `benchmark_sampling.py` and CatBoost from `Catboost/train_catboost.py`, all on the shared protocol in `sampling.py`. Write to a fresh directory so the files above are not overwritten:

```bash
python Catboost/train_catboost.py --iterations 300 --outdir new_run          # cb_full / cb_under (300 iterations, as deployed)
python benchmark_sampling.py --outdir new_run --force-retrain                 # rf_* and xgb_* (full + undersampled), report
python export_to_web.py --model new_run/rf_full.pkl --outdir new_run --onnx-name phishing_rf.onnx --tfidf-name tfidf_data.json
python export_xgb_onnx.py --pkl new_run/xgb_full.pkl --outdir new_run
```

`hybrid/train_hybrid_model_v2.py` was the older RF trainer (removed 2026-12-05; last present at commit `eb59418`): it split the data itself (unstratified) and undersampled by default, so it did not reproduce the deployed RF or the common test set. The Colab scripts in `Xgboost/` produced the hyperparameter search behind `ml_pipelines.BEST_XGB_PARAMS` and the older undersampled artifacts listed above.

## Notes & policy

- **Lost artifact:** the original non-undersampled RF `.pkl` was overwritten in April 2026; only `phishingdetectorExt/phishing_rf.onnx` survives. Training/export scripts now require explicit `--out` / `--outdir` so variants cannot clobber each other.
- **Empty-token quirk:** exported TF-IDF vocabularies contain `''` as a term (the training tokenizer keeps empty strings); the JS/benchmark emulation filters empty tokens (`features.build_tfidf_vector`). This is intentional — keep it when comparing pkl vs ONNX.
- **RF seed:** `ml_pipelines.RF_HPARAMS` sets `random_state` since 2026-10-13. The deployed RF and every RF pickle before that date were fitted without a seed, so retraining reproduces their metrics closely but not their SHA-256.
- **Git tracking:** XGBoost and CatBoost binaries are tracked in git, and so is the deployed `phishingdetectorExt/phishing_rf.onnx` (since 2026-10-13, so a fresh clone can run the default model). Other RF binaries stay ignored via `.gitignore` (`phishing_rf*.onnx`, `*.pkl`, …). Provenance is tracked here by SHA-256. If the repo grows, consider `git rm --cached` for the XGB binaries and rely on this manifest + local/Drive copies.
- **Python:** local runs use Anaconda Python 3.10 (`numpy 1.23.5`, `sklearn 1.2.1`). The XGB pkls were saved under NumPy 2.x on Colab and will **not** load locally until re-saved with `numpy<2`.
