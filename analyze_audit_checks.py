"""Re-check two findings of the independent code audit of commit a36da81 (Dec 2026).

    python analyze_audit_checks.py            # writes docs/audit_checks.md and docs/audit_checks.json

1. Historical tuning overlap. The early XGBoost tuning run (Xgboost/train_xgb_colab.py, default undersampled
   mode) cleaned the same dataset, undersampled the legitimate class with seed 42 and split 80/20 with seed 42.
   That run chose SelectKBest's k from accuracy on its own 20% part and ran RandomizedSearchCV on its 80% part.
   Its partitions are replayed here and intersected with today's common test set (sampling.common_split).
2. Empty-token sensitivity. Training keeps the empty-string token; the extension (utils.js) and
   features.build_tfidf_vector drop it. The frozen external sample (browser variant, 1,000 legitimate +
   500 phishing URLs) is scored by the deployed ONNX files twice: as deployed, and with the empty token kept
   as in training. The models are not changed; this is a sensitivity check, not a new protocol result.

Light: no training, no pickles, no site visits. Run from the repository root.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import roc_auc_score

import features
import sampling

ROOT = Path(__file__).resolve().parent
EXT = ROOT / 'phishingdetectorExt'
OUT_MD, OUT_JSON = ROOT / 'docs' / 'audit_checks.md', ROOT / 'docs' / 'audit_checks.json'
DETECT = 0.60                                 # extension: detected if score > 60%
# deployed-mode counts that must reproduce external_500/external_report.md (browser variant, detected > 60)
EXPECTED = {'rf': (5, 5), 'xgb': (153, 251), 'catboost': (151, 343)}
NAMES = {'rf': 'Random Forest', 'xgb': 'XGBoost', 'catboost': 'CatBoost'}


def overlap():
    df = sampling.load_clean_dataset()
    _, test = sampling.common_split(df)
    pos = df[df.label == 1]
    neg = df[df.label == 0].sample(n=len(pos), random_state=42)
    legacy = pd.concat([neg, pos]).sample(frac=1, random_state=42).reset_index(drop=True)
    fit, holdout = sampling.common_split(legacy)          # same call as the Colab train_test_split
    out = {'test_rows': len(test), 'test_phishing': int(test.label.sum()),
           'test_legitimate': int((test.label == 0).sum())}
    seen = set()
    for key, frame in (('tuning_fit', fit), ('k_selection_holdout', holdout)):
        shared = test[test.url.isin(frame.url)]
        seen.update(shared.url)
        out[key] = {'rows': len(frame), 'shared_with_test': len(shared),
                    'shared_phishing': int(shared.label.sum()), 'shared_legitimate': int((shared.label == 0).sum())}
    both = test[test.url.isin(seen)]
    out['either'] = {'shared_with_test': len(both), 'shared_phishing': int(both.label.sum()),
                     'shared_legitimate': int((both.label == 0).sum())}
    return out


def read_urls(name):
    with (ROOT / 'external_500' / 'frozen' / name).open(encoding='utf-8-sig', newline='') as f:
        return [(r['browser_url'].strip() or r['url'].strip()) for r in csv.DictReader(f)]


def matrix(urls, data, keep_empty):
    vocab, idf = data['vocabulary'], np.asarray(data['idf'], dtype=np.float32)
    assert '' in vocab, 'expected the historical vocabulary with the empty token'
    m = np.zeros((len(urls), len(vocab) + 9), dtype=np.float32)
    for row, url in zip(m, urls):
        word = row[:-9]
        for tok in features.make_tokens(url.lower()):
            if tok in vocab and (keep_empty or tok != ''):
                word[vocab[tok]] = 1
        word *= idf
        norm = np.sqrt(np.sum(word * word))
        if norm > 0:
            word /= norm
        row[-9:] = features.structural_features(url)
    return m


def tokens():
    legit, phish = read_urls('legit_urls.csv'), read_urls('phishing_urls.csv')
    assert (len(legit), len(phish)) == (1000, 500)
    urls, y = legit + phish, np.r_[np.zeros(1000), np.ones(500)]
    rf_vocab = json.loads((EXT / 'tfidf_data.json').read_text(encoding='utf-8'))
    xgb_vocab = json.loads((EXT / 'tfidf_data_xgb.json').read_text(encoding='utf-8'))
    assert all(rf_vocab[k] == xgb_vocab[k] for k in ('vocabulary', 'idf')), 'vocabularies differ'
    prep = json.loads((EXT / 'xgb_preprocessing.json').read_text(encoding='utf-8'))
    deployed, kept = matrix(urls, rf_vocab, False), matrix(urls, rf_vocab, True)
    np.testing.assert_allclose(deployed, features.extract_features_onnx(urls, rf_vocab), atol=1e-6)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    out = {}
    for name in ('rf', 'xgb', 'catboost'):
        sess = ort.InferenceSession(str(EXT / f'phishing_{name}.onnx'), opts, providers=['CPUExecutionProvider'])
        res, dets = {}, []
        for mode, x in (('deployed', deployed), ('empty_token_kept', kept)):
            if name == 'xgb':
                x = features.preprocess_xgb(x, prep)
            scores = sess.run(None, {sess.get_inputs()[0].name: x})[1][:, 1].astype(float)
            det = scores > DETECT
            dets.append(det)
            tp, fp = int(det[y == 1].sum()), int(det[y == 0].sum())
            res[mode] = {'tp': tp, 'fp': fp, 'recall': tp / 500, 'fpr': fp / 1000,
                         'roc_auc': float(roc_auc_score(y, scores))}
        assert (res['deployed']['tp'], res['deployed']['fp']) == EXPECTED[name], (name, res['deployed'])
        res['changed_decisions'] = int(np.sum(dets[0] != dets[1]))
        out[name] = res
    return out


def pct(v):
    return f'{100 * v:.1f}%'


def main():
    ov, tk = overlap(), tokens()
    OUT_JSON.write_text(json.dumps({'overlap': ov, 'empty_token': tk}, indent=2), encoding='utf-8')
    lines = [
        '# Audit checks: historical tuning overlap and empty-token sensitivity',
        '',
        'Generated by `analyze_audit_checks.py` (no training). Source of the two checks: the independent code audit '
        'of commit `a36da81` (Dec 2026); both are recomputed here from the repository data.',
        '',
        '## 1. Overlap of the early XGBoost tuning run with the common test set',
        '',
        'Replay of `Xgboost/train_xgb_colab.py` (default undersampled mode: same cleaning, legitimate URLs sampled '
        'to the phishing count with seed 42, shuffled, stratified 80/20 split with seed 42). That run chose '
        "SelectKBest's k from accuracy on its 20% part and tuned the XGBoost hyperparameters (RandomizedSearchCV, "
        '5-fold) on its 80% part, after fitting the scaler, SelectKBest, the importance mask and PCA on that 80%. '
        'The deployed XGBoost reuses those hyperparameters.',
        '',
        f"Common test set: {ov['test_rows']:,} URLs ({ov['test_phishing']:,} phishing, {ov['test_legitimate']:,} "
        'legitimate).',
        '',
        '| Early-run partition | Rows | Test URLs inside | of which phishing | of which legitimate |',
        '|---|---:|---:|---:|---:|',
    ]
    for key, label in (('tuning_fit', '80% tuning part'), ('k_selection_holdout', '20% k-selection part')):
        r = ov[key]
        lines.append(f"| {label} | {r['rows']:,} | {r['shared_with_test']:,} | {r['shared_phishing']:,} | "
                     f"{r['shared_legitimate']:,} |")
    e = ov['either']
    lines += [f"| either | — | {e['shared_with_test']:,} | {e['shared_phishing']:,} | {e['shared_legitimate']:,} |",
              '',
              'Every phishing URL of the test set was in the early run (undersampling kept all phishing URLs). '
              'The size of the resulting optimism is not measured.',
              '',
              '## 2. Empty-token sensitivity on the frozen external sample',
              '',
              'Deployed ONNX files, browser variant, detected = score > 60%. "Deployed" drops the empty token like '
              'the extension; "kept" adds it back as in training. Deployed counts reproduce `external_500/external_report.md`.',
              '',
              '| Model | Recall deployed | Recall kept | FPR deployed | FPR kept | ROC-AUC deployed | ROC-AUC kept | Changed decisions (of 1,500) |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in tk.items():
        d, k = r['deployed'], r['empty_token_kept']
        lines.append(f"| {NAMES[name]} | {pct(d['recall'])} ({d['tp']}/500) | {pct(k['recall'])} ({k['tp']}/500) | "
                     f"{pct(d['fpr'])} ({d['fp']}/1000) | {pct(k['fpr'])} ({k['fp']}/1000) | {d['roc_auc']:.3f} | "
                     f"{k['roc_auc']:.3f} | {r['changed_decisions']} |")
    lines += ['', 'The models are unchanged; only the tokenisation at scoring time differs.', '']
    OUT_MD.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
