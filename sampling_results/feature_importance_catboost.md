# Feature Importance — CatBoost (deployed model)

Model: `sampling_results\cb_full.pkl` (300 trees; SHA-256 `8b6a6684f2c765e1…`). Read from the trained model; the test set is not used.
Measure: PredictionValuesChange, scaled to sum to 1. Random Forest (MDI) and XGBoost (gain of the pruning model) use other measures: compare ranks across models, not raw values.

## Top 20

| Rank | Feature | Type | Importance |
|---:|---|---|---:|
| 1 | `http:` | tfidf | 0.522652 |
| 2 | `https:` | tfidf | 0.339109 |
| 3 | `subdomain_level` | structural | 0.037392 |
| 4 | `url_length` | structural | 0.008497 |
| 5 | `entropy` | structural | 0.008136 |
| 6 | `dot_count` | structural | 0.006708 |
| 7 | `sites.google.com` | tfidf | 0.006590 |
| 8 | `is_common_tld` | structural | 0.006207 |
| 9 | `wp` | tfidf | 0.005772 |
| 10 | `digit_ratio` | structural | 0.005680 |
| 11 | `login` | tfidf | 0.005525 |
| 12 | `php` | tfidf | 0.004285 |
| 13 | `000webhostapp` | tfidf | 0.003973 |
| 14 | `google` | tfidf | 0.003314 |
| 15 | `dash_count` | structural | 0.002776 |
| 16 | `slash_count` | structural | 0.002379 |
| 17 | `blogspot` | tfidf | 0.002193 |
| 18 | `wixsite` | tfidf | 0.002133 |
| 19 | `br` | tfidf | 0.001804 |
| 20 | `org` | tfidf | 0.001668 |

Scheme tokens: `http:` 0.5227, `https:` 0.3391 (together 0.8618); nine structural features together 0.0779.

## Nine structural features

| Feature | Importance | Rank (of 1,509) |
|---|---:|---:|
| `url_length` | 0.008497 | 4 |
| `dot_count` | 0.006708 | 6 |
| `slash_count` | 0.002379 | 16 |
| `dash_count` | 0.002776 | 15 |
| `at_count` | 0.000088 | 73 |
| `digit_ratio` | 0.005680 | 10 |
| `entropy` | 0.008136 | 5 |
| `is_common_tld` | 0.006207 | 8 |
| `subdomain_level` | 0.037392 | 3 |

## Structural features across the three models (rank of 1,509)

| Feature | RF rank | RF MDI | XGB rank | XGB survived pruning | CatBoost rank | CatBoost importance |
|---|---:|---:|---:|:--:|---:|---:|
| `url_length` | 7 | 0.0198 | 64 | yes | 4 | 0.0085 |
| `dot_count` | 4 | 0.0689 | 67 | yes | 6 | 0.0067 |
| `slash_count` | 21 | 0.0069 | 107 | yes | 16 | 0.0024 |
| `dash_count` | 15 | 0.0121 | 99 | yes | 15 | 0.0028 |
| `at_count` | 23 | 0.0059 | 61 | yes | 73 | 0.0001 |
| `digit_ratio` | 6 | 0.0249 | 88 | yes | 10 | 0.0057 |
| `entropy` | 10 | 0.0151 | 48 | yes | 5 | 0.0081 |
| `is_common_tld` | 27 | 0.0043 | 20 | yes | 8 | 0.0062 |
| `subdomain_level` | 3 | 0.1031 | 4 | yes | 3 | 0.0374 |
