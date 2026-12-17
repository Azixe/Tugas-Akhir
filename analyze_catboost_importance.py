"""Feature importance of the deployed CatBoost model (RQ2, Bab 4), next to Random Forest and XGBoost.

CatBoost is trained on the raw 1,509 features (1,500 TF-IDF tokens + 9 structural), like Random Forest, so its
importances can be read straight from the deployed model: nothing is retrained. The measure is CatBoost's default
for classification, PredictionValuesChange (how much the prediction changes, on average, when the feature's value
changes), scaled here to sum to 1. RF (MDI) and XGBoost (gain of the pruning model) use other measures, so compare
ranks across models rather than raw values.

Usage (repo root):
    python analyze_catboost_importance.py

Inputs:
    sampling_results/cb_full.pkl          deployed CatBoost (300 iterations; source of phishing_catboost.onnx, MODELS.md)
    sampling_results/feature_importance.json   RF and XGBoost results (analyze_feature_importance.py), for the table
Outputs:
    sampling_results/feature_importance_catboost.md
    sampling_results/feature_importance_catboost.json
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_feature_importance import STRUCT_NAMES, feature_names, top_features  # noqa: E402

OUTDIR = 'sampling_results'
PKL = os.path.join(OUTDIR, 'cb_full.pkl')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    art = joblib.load(PKL)
    model, fx = art['model'], art['feature_extractor']
    imp = np.asarray(model.get_feature_importance(), dtype=float)   # PredictionValuesChange, sums to 100
    imp = imp / imp.sum()
    names, n_text = feature_names(fx)
    assert len(imp) == len(names), (len(imp), len(names))

    order = np.argsort(imp)[::-1]
    rank_of = {int(i): r + 1 for r, i in enumerate(order)}
    struct = {name: {'importance': round(float(imp[n_text + j]), 6), 'rank': rank_of[n_text + j]}
              for j, name in enumerate(STRUCT_NAMES)}
    scheme = {tok: round(float(imp[names.index(tok)]), 6) for tok in ('http:', 'https:') if tok in names}
    result = {
        'model': PKL, 'sha256': sha256(PKL), 'measure': 'PredictionValuesChange, scaled to sum to 1',
        'iterations': int(model.tree_count_), 'n_features': len(imp), 'n_text': n_text,
        'top20': top_features(imp, names), 'structural': struct,
        'scheme_tokens': scheme, 'scheme_share': round(sum(scheme.values()), 6),
        'structural_share': round(float(imp[n_text:].sum()), 6),
    }
    with open(os.path.join(OUTDIR, 'feature_importance_catboost.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    other = {}
    path = os.path.join(OUTDIR, 'feature_importance.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            other = json.load(f)

    lines = [
        '# Feature Importance — CatBoost (deployed model)', '',
        f"Model: `{PKL}` ({result['iterations']} trees; SHA-256 `{result['sha256'][:16]}…`). "
        'Read from the trained model; the test set is not used.',
        f"Measure: {result['measure']}. Random Forest (MDI) and XGBoost (gain of the pruning model) use other "
        'measures: compare ranks across models, not raw values.', '',
        '## Top 20', '', '| Rank | Feature | Type | Importance |', '|---:|---|---|---:|']
    for r in result['top20']:
        lines.append(f"| {r['rank']} | `{r['feature']}` | {r['type']} | {r['importance']:.6f} |")
    lines += ['', f"Scheme tokens: " + ', '.join(f'`{k}` {v:.4f}' for k, v in scheme.items())
              + f" (together {result['scheme_share']:.4f}); nine structural features together "
              f"{result['structural_share']:.4f}.", '',
              '## Nine structural features', '', '| Feature | Importance | Rank (of 1,509) |', '|---|---:|---:|']
    for name, s in struct.items():
        lines.append(f"| `{name}` | {s['importance']:.6f} | {s['rank']} |")
    if other:
        lines += ['', '## Structural features across the three models (rank of 1,509)', '',
                  '| Feature | RF rank | RF MDI | XGB rank | XGB survived pruning | CatBoost rank | CatBoost importance |',
                  '|---|---:|---:|---:|:--:|---:|---:|']
        for name in STRUCT_NAMES:
            r, x, c = other['rf']['structural'][name], other['xgb']['structural'][name], struct[name]
            lines.append(f"| `{name}` | {r['rank']} | {r['importance']:.4f} | {x['rank']} | "
                         f"{'yes' if x['survived_mask'] else 'no'} | {c['rank']} | {c['importance']:.4f} |")
    lines.append('')
    with open(os.path.join(OUTDIR, 'feature_importance_catboost.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('Saved: feature_importance_catboost.md / .json')
    print('  top 3:', [(t['feature'], t['importance']) for t in result['top20'][:3]])
    print('  scheme share:', result['scheme_share'], '| structural share:', result['structural_share'])


if __name__ == '__main__':
    main()
