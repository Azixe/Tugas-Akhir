# Runs of 6 Dec 2026 (first version of the script): do not use

- XGBoost and CatBoost: the extension's process ended about 30 s after the popup was closed, before the first scan. The first script version then followed a different extension's process (no memory jump, 0% CPU at every scan), so these two runs do not measure Phishing Detector.
- Random Forest: valid until 111 s (model load at the first scan: 31.6 → 81.7 MiB, CPU peak 93.8%; process ended 31 s after the last scan). Rows after 114.5 s belong to another process. Its schedule (scans at 20/50/80 s) also differs from the current one (15/35/55 s), so it cannot be combined with new runs.
