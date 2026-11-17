# Manual checks — P-02 / P-03 / functional

**Current results: the full re-run of 2026-11-15 (section below).** The 2026-09-21 / 2026-09-29
sessions further down are kept as history; they were measured on older builds and on Chrome 153.

## Re-run 2026-11-15 — three-model build (extension 3.4), Chrome 157.0.8103.51

> Machine: Windows 10, 12 logical cores, 32 GB. Procedure and raw entries:
> `CHECKLIST_uji_ulang_2026-11.md`. Screenshots: `screenshots/2026-11/`. Model files unchanged
> since 2026-09-29 (see `MODELS.md`). P-01 (latency) was not repeated; it stays the 2026-09-29
> Chrome 153 run in `benchmark_browser_report.md`.

### P-02 / P-03 — Chrome Task Manager, row "Extension: Phishing Detector (RF + XGBoost + CatBoost)"

| Condition | Task Manager | ≈ MiB | CPU | Screenshot |
|---|---:|---:|---:|---|
| Idle after load (popup opened once, closed) | 38,384K | 37.5 | 0.0% | `a1_idle.png` |
| After a legitimate scan with RF (YouTube, popup scan) | 90,368K | 88.3 | 2.5% | `a2_scan_legit_rf.png` |
| Model switch RF → XGBoost (session init) | 134,684K | 131.5 | 29.6% | `a3_model_switch.png` |
| Three sessions loaded (XGBoost → CatBoost → RF) | 113,792K | 111.1 | 24.0% | `a4_three_models.png` |
| Legitimate scan with CatBoost (model selected, then scan) | 123,280K | 120.4 | 28.5% | `a5_scan_catboost.png` |
| Blocked page open (separate "⚠ Blocked" process) | 93,220K | 91.0 | 1.3% | `a6_blocked_page.png` |

- Against the Bab 3 targets: idle 37.5 MiB (< 50 MB, met), peak of the extension process
  131.5 MiB (< 150 MB, met), highest CPU reading 29.6% (< 30%, met by 0.4 points).
- The CPU readings are single Task Manager samples taken right after a model was selected in
  the popup, so they catch part of the ONNX/WASM session initialisation; a sample taken at a
  different moment can be lower or higher. The 2026-09-21 session read 49.3% for the same event.
- 88.3 is 90,368 / 1,024 = 88.25 rounded half up.

### Functional (black-box) cases — all 13 passed

Safe test URL: `https://example.com/recovery-customer-login.php`. Scores were predicted
beforehand from the deployed ONNX files through the extension feature path (RF 70.0%,
XGBoost 100.0%, CatBoost 99.6%) and matched what the extension displayed.

| Case | What was tested | Expected | Result | Screenshot |
|---|---|---|---|---|
| BB-01 | Automatic scan of a safe URL (RF, `https://www.example.com/`) | Page opens, no banner, no block | Pass | `bb01_safe.png` |
| BB-02 | Warning banner in the 60–80% band (RF) | Orange banner, 70.0% | Pass | `bb02_banner.png` |
| BB-03 | Banner buttons Details and Dismiss | Modal shows URL and score; banner disappears | Pass | `bb03_details.png` |
| BB-04 | Trust Site from the banner | Domain whitelisted; no banner after reload | Pass | `bb04_trust_banner.png` |
| BB-05 | Remove the domain from the whitelist in the popup | Banner appears again | Pass | — |
| BB-06 | Block page above 80% (XGBoost) | Tab redirected; URL and 100.0% shown | Pass | `bb06_blocked.png` |
| BB-07 | Go Back | Returns to the previous page | Pass | — |
| BB-08 | Continue (one-time bypass) | First visit passes, next visit blocked again | Pass | `bb08_continue.png` |
| BB-09 | Trust Site from the block page | Domain whitelisted; URL opens without a block | Pass | `bb09_trust_blocked.png` |
| BB-10 | Static whitelist (XGBoost, same path on `github.com`) | No block, no banner | Pass | `bb10_static_whitelist.png` |
| BB-11 | Manual popup scan with each model | RF SUSPICIOUS 70.0%; XGBoost PHISHING 100.0%; CatBoost PHISHING 99.6% | Pass | `bb11_popup_*.png` |
| BB-12 | Model choice survives an extension reload | Popup still shows the last model | Pass | — |
| BB-13 | Block page with CatBoost | Block page, 99.6% | Pass | `bb13_blocked_catboost.png` |

- BB-10: the popup scan of the GitHub URL shows PHISHING 99.9% with XGBoost, while the page
  itself is not blocked. The popup scan path does not consult the static whitelist (by design);
  automatic navigation scanning does.
- Service-worker Network tab during three site visits (`c1_network_sw.png`): three requests,
  all to the extension's own files (`tfidf_data.json`, `phishing_catboost.onnx`,
  `ort-wasm-simd.wasm`); no request to another host.
- No live phishing URL was opened in this run.
- After this run the extension code was hardened (2026-11-15): Trust Site handlers in
  `content.js` now require a real user click, the details modal sets the URL as text, the
  unused `scripting` permission and the Google Fonts link in `popup.html` were removed.
  BB-03 (Details / Dismiss) and BB-04 (Trust Site from the banner) were repeated on the patched
  build on 2026-11-15 and gave the same results as in the table above. The popup appearance
  after the font change and Trust Site on the block page (BB-09, code unchanged) were not
  re-checked.

---

# History — v3.2 session 2026-09-21; P-02/P-03 re-check v3.4 2026-09-29

> Machine: Chrome 153 (Windows, 12 logical cores, 32 GB). The functional clicks and the original P-02/P-03 table were measured on **v3.2** (2026-09-21); P-01 was re-measured on **v3.4** (three models incl. CatBoost, 2026-09-29; previous P-01 re-measure was v3.3) and P-02/P-03 were re-checked on **v3.4** with all three sessions loaded.
> Screenshots live in this folder.

## P-02 — Extension memory (Chrome Task Manager)

| Condition | Task Manager | ≈ MiB | Screenshot |
|---|---:|---:|---|
| Idle after load (popup closed) | 52,952K | 51.7 | `screenshots/p02_memory_idle.png` |
| After a legitimate scan (YouTube) | 121,728K | 118.9 | `screenshots/p02_memory_scan_legit.png` |
| After switching models (RF ⇄ XGB) | 127,296K | 124.3 | `screenshots/p02_p03_model_switch.png` |
| Blocked page open ("⚠ Blocked" entry) | 138,276K | 135.0 | `screenshots/p02_memory_blocked_page.png` |

- The "⚠ Blocked" row is a **separate extension process** for `blocked.html`, not the service worker.
- The process entry only appears once the MV3 service worker has started; opening the popup briefly showed ~110 MB before settling at 52.9 MB.
- Against the Bab 3 targets (idle < 50 MB, peak < 150 MB): idle is marginally above (51.7 MiB), peak is below (135.0 MiB).

### Re-check v3.4 — three models loaded (2026-09-29)

| Condition | Task Manager | ≈ MiB | Screenshot |
|---|---:|---:|---|
| All three sessions loaded (RF + XGB + CatBoost, after switching in the popup) | 117,476K | 114.7 | `screenshots/p02_memory_three_models.png` |
| After a legitimate scan with CatBoost (YouTube) | 115,384K | 112.7 | `screenshots/p02_p03_catboost_scan.png` (memory + CPU in one capture) |

- With three sessions loaded the peak (114.7 MiB) is **below** the v3.2 two-model reading
  (124.3 MiB): readings settle between events, and MV3 evicts the idle worker (~30 s), which
  resets memory to baseline. Both remain under the 150 MB peak target.
- Process name confirms the deployed trio: *"Extension: Phishing Detector (RF + XGBoost + CatBoost)"*.

## P-03 — CPU (Chrome Task Manager)

| Condition | CPU | Screenshot |
|---|---:|---|
| Idle | 0.0% | `screenshots/p03_cpu_idle.png` |
| Scan with the model loaded | 4.5% | `screenshots/p03_cpu_scan.png` |
| Model switch / session init transient | 49.3% | `screenshots/p02_p03_model_switch.png` |
| Scan with CatBoost (v3.4 re-check, merged capture) | 9.0% | `screenshots/p02_p03_catboost_scan.png` |

- Steady-state scans stay at ~4.5% (target < 30%). The 49.3% reading is the one-time
  ONNX/WASM session load (~240 ms); because MV3 evicts the idle service worker, this
  transient can recur on the first scan after an eviction.
- The v3.4 CatBoost scan registered 9.0% (captured while the scan ran); still far below
  the 30% target.

## Functional tests

| Check | Result | Screenshot |
|---|---|---|
| Warning banner (RF, 70.0%, crafted safe URL) | Banner displayed; Trust / Details / Dismiss work | `screenshots/functional_banner_70pct.png` |
| Blocked page (XGB, live PhishTank URL, 81.4%) | URL + confidence render; Go Back / Continue (one-time bypass) / Trust Site all work | `screenshots/functional_blocked_page_81pct.png` |
| Popup PHISHING | "High Risk (81.4%)" · XGBoost · 2.6 ms | `screenshots/popup_phishing_xgb.png` |
| Popup SAFE | "Low Risk (7.8%)" · Random Forest · 1.0 ms | `screenshots/popup_safe_rf.png` |

- The blocked URL (`zyncrogeldplatform.de`) was a fresh PhishTank `online-valid` sample
  collected on 2026-09-21.
- The blocked-page screenshot also proves the MV3 CSP fix: previously the inline script
  was blocked, so the page showed "Loading…" and the buttons were dead.
- The SAFE popup used `https://www.youtube.com/`; the popup scan path scores the active
  tab directly and does not consult the static whitelist (by design).
- v3.3 spot check (Python, same crafted URL): XGB blocks it at 100.0% and RF scores
  70.0% (banner); the v3.2 screenshots remain representative of the UI.
