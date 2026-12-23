# Perancangan dan Evaluasi Ekstensi Browser Client-Side untuk Deteksi URL Phishing Berbasis Fitur Leksikal Menggunakan Random Forest, XGBoost, dan CatBoost

> **Repositori Tugas Akhir — Program Studi Sarjana Teknik Informatika, Universitas Telkom (Kampus Purwokerto)**  
> **Penulis:** Maulana Ibrahim Tirtodiningrat (`2211102226`)

---

## Ringkasan

Mekanisme pertahanan *browser* konvensional berbasis *blacklist*, seperti *Google Safe Browsing*, memiliki keterlambatan deteksi rata-rata 4,5 hari, sedangkan situs *phishing* modern memiliki median masa aktif hanya sekitar 5,46 jam. Sebaliknya, deteksi berbasis *server* eksternal menimbulkan latensi jaringan dan mengharuskan pengiriman riwayat URL pengguna ke pihak ketiga.

Repositori ini berisi implementasi **ekstensi Google Chrome mandiri (*standalone*, Manifest V3)** yang menjalankan inferensi *Machine Learning* **100% di sisi klien (*client-side*)** melalui **ONNX Runtime Web (WebAssembly)** tanpa mengirim URL ke *server* mana pun, beserta *pipeline* Python untuk pelatihan, konversi ONNX, *benchmark* kinerja, ablasi fitur, dan evaluasi generalisasi eksternal terhadap tiga model berbasis pohon (**Random Forest**, **XGBoost**, dan **CatBoost**).

**Temuan utama penelitian:**
- **Kelayakan arsitektur *client-side* terbukti:** ketiga model berukuran `< 2 MB`, merespons dalam rata-rata **0,98–1,23 ms** (*warm start*) di dalam *browser*, menghasilkan prediksi yang **100% identik** dengan *pipeline* Python pada 1.000 URL uji, dan memenuhi batas memori ekstensi.
- **Kinerja *in-distribution* vs *out-of-distribution* bertolak belakang:** pada *test set* dari *dataset* yang sama (90.036 URL), ketiga model mencapai *recall* **95,70%–98,33%** dengan *False Positive Rate* (FPR) **< 0,14%**. Namun, pada uji eksternal dengan protokol yang dibekukan di muka (1.000 URL *legitimate* Tranco + 500 URL *phishing* PhishTank), nilai ROC-AUC ketiganya turun ke **0,495–0,553** (mendekati tebakan acak).
- **Penyebabnya terukur (*shortcut learning*):** model memanfaatkan artefak pengumpulan *dataset*—khususnya ketiadaan skema `http://` (`0,00%`) dan dominasi awalan `www.` (`99,80%`) pada kelas *legitimate*—serta ketimpangan sebaran TLD. Pelatihan ulang tanpa *shortcut* awalan maupun penambahan *n-gram* karakter pada *host* belum menghasilkan model yang memenuhi batas operasional `FPR ≤ 2%` di luar *dataset*.

---

## Daftar Isi

1. [Coba Langsung Ekstensi Chrome](#coba-langsung-ekstensi-chrome)
2. [Arsitektur Sistem & Alur Deteksi](#arsitektur-sistem--alur-deteksi)
3. [Metodologi Fitur & Spesifikasi Model](#metodologi-fitur--spesifikasi-model)
4. [Ringkasan Hasil Eksperimen](#ringkasan-hasil-eksperimen)
5. [Peta Struktur Repositori](#peta-struktur-repositori)
6. [Panduan Reproduksi Eksperimen](#panduan-reproduksi-eksperimen)

---

## Coba Langsung Ekstensi Chrome

Seluruh berkas model ONNX dan kamus fitur yang di-*deploy* (versi **3.4**, *"model dasar"*) sudah disertakan di dalam folder `phishingdetectorExt/`, sehingga ekstensi dapat langsung dimuat tanpa menjalankan pelatihan Python terlebih dahulu:

1. Buka Google Chrome dan akses `chrome://extensions/`.
2. Aktifkan **Developer mode** di pojok kanan atas.
3. Klik **Load unpacked** di pojok kiri atas, lalu pilih folder `phishingdetectorExt/`.
4. Ekstensi **"Phishing Detector (RF + XGBoost + CatBoost)"** siap digunakan dari bilah alat *browser*.

### Fitur Ekstensi
- **Pemilih Model (*Model Switcher*):** beralih antarmodel (*Random Forest*, *XGBoost*, *CatBoost*) secara langsung dari *popup*; pilihan tersimpan di `chrome.storage.local`.
- **Pemindaian Navigasi Otomatis:** memantau navigasi tab utama melalui `webNavigation.onBeforeNavigate` dan menerapkan dua ambang batas keputusan terhadap skor probabilitas *phishing*:
  - **Skor `> 80%` (*Phishing / High Risk*):** mengalihkan tab ke halaman blokir internal (`blocked.html`) yang dilengkapi tombol *Go Back*, *Trust Site*, dan *Continue* (*session bypass* satu kali agar tidak memicu pengalihan berulang).
  - **Skor `60% < p ≤ 80%` (*Suspicious / Medium Risk*):** menyuntikkan *banner* peringatan melalui `content.js` dengan modal rincian skor serta tombol *Trust Site* dan *Dismiss*.
  - **Skor `≤ 60%` (*Safe / Low Risk*):** navigasi berlanjut tanpa intervensi.
- **Manajemen *Whitelist*:** mengecualikan 12 domain populer bawaan serta daftar domain aman yang dikelola pengguna melalui *popup* atau tombol *Trust Site*.
- **Halaman *Benchmark* Internal (`bench.html`):** mengukur latensi inisialisasi dan pemindaian 1.000 URL langsung di dalam *runtime* ekstensi untuk pencocokan paritas terhadap Python.

*(Catatan keterbatasan arsitektur Manifest V3 seperti sifat pemblokiran best-effort dan masa hidup memori service worker didokumentasikan di [`docs/extension-known-issues.md`](docs/extension-known-issues.md).)*

---

## Arsitektur Sistem & Alur Deteksi

```
                         [ Pengguna Membuka URL ]
                                    │
                                    ▼
                 [ Event: webNavigation.onBeforeNavigate ]
                                    │
                                    ▼
               Apakah domain ada di Whitelist (statis / pengguna)
                        atau memiliki Session Bypass?
               ├─── Ya  ───▶ [ Lewati Pemindaian / Izinkan ]
               └─── Tidak ──▶ [ Ekstraksi 1.509 Fitur di utils.js ]
                              (1.500 TF-IDF kata + 9 fitur struktural)
                                    │
                                    ├──▶ RF / CatBoost : 1.509 fitur langsung
                                    └──▶ XGBoost       : Scaler → Seleksi (177) → PCA (149)
                                    │
                                    ▼
                     [ Inferensi ONNX Runtime Web (WASM) ]
            (phishing_rf.onnx / phishing_xgb.onnx / phishing_catboost.onnx)
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
     Skor > 80%              60% < Skor ≤ 80%            Skor ≤ 60%
    (High Risk)               (Medium Risk)              (Low Risk)
          │                         │                         │
          ▼                         ▼                         ▼
 [ Alihkan ke blocked.html ]  [ Banner Peringatan ]    [ Navigasi Aman ]
 (Go Back / Trust / Continue)  (via content.js DOM)   (tanpa intervensi)
```

---

## Metodologi Fitur & Spesifikasi Model

### 1. Dataset & Protokol Pembagian Data
- **Sumber:** K. S. Jishnu dan B. Arthi, *"Phishing URL dataset"*, Mendeley Data, V1, 2024 ([doi:10.17632/vfszbj9b36.1](https://doi.org/10.17632/vfszbj9b36.1), lisensi CC BY 4.0). Setelah pemeriksaan nilai kosong dan duplikasi, seluruh **450.176 URL** digunakan (`345.738` *legitimate* dan `104.438` *phishing*, rasio `3,3:1`).
- **Pembagian data:** data dibagi lebih dulu dengan *Stratified Hold-out* **80:20** (`seed 42` di [`sampling.py`](sampling.py)) menjadi **360.140 URL data latih** dan **90.036 URL *test set* bersama** (`69.148` *legitimate*, `20.888` *phishing`). Seluruh transformasi yang dipelajari (kosakata TF-IDF, `StandardScaler`, seleksi fitur, dan PCA) hanya di-*fit* pada data latih. Batasnya: varian data latih dan jumlah iterasi CatBoost dipilih dengan melihat *test set* yang sama, dan *hyperparameter* XGBoost berasal dari pencarian awal ([`Xgboost/train_xgb_colab.py`](Xgboost/train_xgb_colab.py)) yang datanya sudah memuat seluruh `20.888` URL *phishing* *test set* ([`docs/audit_checks.md`](docs/audit_checks.md)), sehingga metrik *test set* model dasar berpotensi optimistis.

### 2. Ekstraksi Fitur Leksikal (1.509 Fitur)
Seluruh fitur dihitung murni dari *string* URL tanpa mengunduh konten halaman maupun meminta data WHOIS/DNS:
- **1.500 Fitur TF-IDF Tingkat Kata:** URL diubah ke huruf kecil lalu dipecah secara berjenjang pada `/`, `-`, dan `.` (menyimpan segmen sebelum dan sesudah pemecahan titik, menghapus token `com` dan `www`, frekuensi biner per URL, normalisasi L2, dibatasi pada 1.500 token teratas di data latih).
- **9 Fitur Struktural URL:**

| No | Fitur | Definisi Teknis | Rasional Deteksi |
|:--:|:---|:---|:---|
| 1 | `url_length` | Panjang total karakter URL | URL *phishing* kerap panjang untuk menyamarkan nama domain. |
| 2 | `dot_count` | Jumlah titik (`.`) di seluruh URL | Menangkap penumpukan subdomain dan pemisah semu pada *path*. |
| 3 | `slash_count` | Jumlah garis miring (`/`) termasuk skema | Mengukur kedalaman direktori URL. |
| 4 | `dash_count` | Jumlah tanda hubung (`-`) | Umum dipakai pada domain tiruan (misal `secure-login-...`). |
| 5 | `at_count` | Jumlah simbol `@` | Mengaburkan bagian otoritas URL di depan `@`. |
| 6 | `digit_ratio` | Proporsi karakter angka terhadap panjang URL | Menangkap deretan angka acak pada URL yang dibangkitkan otomatis. |
| 7 | `entropy` | Entropi Shannon (basis 2, dalam bit) | Mengukur keacakan sebaran karakter pada *string* URL. |
| 8 | `is_common_tld` | Indikator biner akhiran URL pada 7 TLD umum (`.com`, `.org`, `.net`, `.edu`, `.gov`, `.id`, `.co.id`), boleh diikuti `/` | Membedakan URL yang berakhir pada TLD umum vs ekstensi domain lain. |
| 9 | `subdomain_level` | Jumlah titik pada bagian *host* setelah skema dilepas | Proksi ringan kedalaman subdomain tanpa daftar *public suffix*. |

> **Paritas Fitur Python ↔ JavaScript:** Logika ekstraksi fitur dijaga identik antara [`features.py`](features.py) (sisi Python) dan [`phishingdetectorExt/utils.js`](phishingdetectorExt/utils.js) (sisi ekstensi), serta diuji otomatis melalui `tests/test_features_parity.py`. Satu perbedaan historis yang disengaja terhadap jalur pelatihan `.pkl`: *tokenizer* pelatihan mempertahankan token *string* kosong (`''`), sedangkan jalur inferensi ekstensi membuangnya; hal ini hanya membedakan `37` (RF), `148` (XGBoost), dan `3` (CatBoost) prediksi dari `90.036` URL *test set*.

### 3. Spesifikasi Model Dasar pada Ekstensi (v3.4)

Ketiga model dasar dilatih pada **data latih penuh** (360.140 URL, tanpa *undersampling*) untuk menekan *false positive*. Rincian artefak dan *checksum* SHA-256 tercatat di [`MODELS.md`](MODELS.md) (`1 KB = 1.024 byte`):

| Aspek | Random Forest | XGBoost | CatBoost |
|:---|:---|:---|:---|
| **Alur Fitur Input** | 1.509 fitur mentah langsung | `1.509` → `StandardScaler` → `SelectKBest` (`k=all`) → pemangkasan *importance* (`177`) → PCA 95% (`149`) | 1.509 fitur mentah langsung (identik dengan RF) |
| **Hyperparameter Utama** | 100 pohon, `max_depth=15`, `min_samples_split=10`, `min_samples_leaf=4` | 700 pohon, `max_depth=5`, `learning_rate=0.1`, `reg_alpha=0.1`, `reg_lambda=2` | 300 iterasi, `depth=6`, `learning_rate=0.1` |
| **Berkas ONNX** | `phishing_rf.onnx` (**730 KB**) | `phishing_xgb.onnx` (**1.291 KB**) | `phishing_catboost.onnx` (**1.618 KB**) |
| **Berkas Pendamping JSON** | `tfidf_data.json` (52 KB) | `tfidf_data_xgb.json` (52 KB) + `xgb_preprocessing.json` (640 KB) | Memakai `tfidf_data.json` milik RF (52 KB) |
| **Waktu Pelatihan Lokal** | ± 40 detik | ± 3,9 menit | ± 1,2 menit |

---

## Ringkasan Hasil Eksperimen

### 1. Kinerja *In-Distribution* & Studi *Undersampling* (`test set` bersama: 90.036 URL)

Pelatihan pada data penuh menurunkan jumlah *false positive* secara tajam dibandingkan *random undersampling* 1:1 (167.100 URL) dengan penurunan *recall* yang kecil (jalur `.pkl`, ambang batas klasifikasi `0,5`; sumber: [`sampling_results/sampling_report.md`](sampling_results/sampling_report.md)):

| Varian Model | Data Latih | Akurasi | Presisi | Recall | F1-Score | FPR | FP | FN |
|:---|---:|:---:|:---:|:---:|:---:|:---:|---:|---:|
| RF (*Undersampled*) | 167.100 | 99,24% | 99,70% | 97,02% | 98,34% | 0,088% | 61 | 623 |
| **RF (*Full Dataset*) ⭐** | 360.140 | 99,04% | **100,00%** | 95,87% | 97,89% | **0,001%** | **1** | 863 |
| XGBoost (*Undersampled*) | 167.100 | 99,46% | 98,83% | **98,87%** | 98,85% | 0,354% | 245 | 237 |
| **XGBoost (*Full Dataset*) ⭐** | 360.140 | 99,55% | 99,57% | 98,48% | 99,03% | 0,127% | 88 | 317 |
| CatBoost (*Undersampled*) | 167.100 | 99,57% | 99,55% | 98,60% | 99,07% | 0,136% | 94 | 293 |
| **CatBoost (*Full Dataset*) ⭐** | 360.140 | **99,59%** | 99,90% | 98,35% | **99,12%** | 0,030% | 21 | 345 |

*⭐ = varian yang di-deploy sebagai model dasar pada ekstensi.*

- **Tidak terlihat *overfitting* yang berarti (*in-distribution*):** selisih F1 antara data latih (360.140 URL) dan data uji kurang dari `0,1` poin persentase pada RF serta CatBoost, dan `0,67` poin persentase pada XGBoost ([`sampling_results/overfitting_report.md`](sampling_results/overfitting_report.md)).
- **Catatan pembagian acak:** `70,05%` URL pada *test set* berada pada *host* yang sudah muncul di data latih (`78,68%` pada tingkat domain dua label), sehingga metrik di atas mengukur kinerja *in-distribution* ([`sampling_results/dataset_split_report.md`](sampling_results/dataset_split_report.md)).

### 2. Efisiensi Komputasi: PKL vs ONNX & Pengujian di Dalam *Browser*

**Perbandingan di lingkungan Python** (metrik pada 90.036 URL dengan baris `.onnx` melalui jalur fitur ekstensi dan ambang `0,5`; latensi & RSS pada 1.000 URL dengan *baseline* *interpreter* ±154 MB; sumber: [`docs/benchmark_pkl_vs_onnx_full.md`](docs/benchmark_pkl_vs_onnx_full.md), [`external_posthoc/posthoc_report.md`](external_posthoc/posthoc_report.md), [`sampling_results/latency_report.md`](sampling_results/latency_report.md), [`sampling_results/memory_report.md`](sampling_results/memory_report.md)):

| Model & Format | Akurasi / Recall / F1 / FPR | Latensi Rata-Rata | RSS Proses Python | Ukuran Model |
|:---|:---:|:---:|:---:|:---:|
| Random Forest (`.pkl`) | 99,04% / 95,87% / 97,89% / 0,001% | 25,8 ms | 256,4 MB | 7.529 KB |
| **Random Forest (`.onnx`)** | 99,00% / 95,70% / 97,80% / 0,003% | **5,2 ms** | **165,0 MB** | **730 KB** |
| XGBoost (`.pkl`) | 99,55% / 98,48% / 99,03% / 0,127% | 3,9 ms | 261,8 MB | 7.830 KB |
| **XGBoost (`.onnx`)** | 99,47% / 98,20% / 98,86% / 0,139% | 7,2 ms | **170,9 MB** | **1.291 KB** (+640 KB JSON) |
| CatBoost (`.pkl`) | 99,59% / 98,35% / 99,12% / 0,030% | 7,2 ms | 284,8 MB | 7.191 KB |
| **CatBoost (`.onnx`)** | 99,59% / 98,33% / 99,11% / 0,030% | **5,2 ms** | **168,2 MB** | **1.618 KB** |

*(Waktu inferensi model ONNX saja tanpa ekstraksi fitur: `0,038–0,051 ms` per URL.)*

**Kinerja langsung di dalam ekstensi Google Chrome** ([`browser_bench/benchmark_browser_report.md`](browser_bench/benchmark_browser_report.md), [`browser_bench/timeseries/combined_20261206.md`](browser_bench/timeseries/combined_20261206.md), [`docs/thesis_figure_sources.md`](docs/thesis_figure_sources.md)):

| Model di Ekstensi | Inisialisasi Sesi (*Cold*) | Respons *Warm* (Rata-rata / p95) | Fitur + Model *Warm* (Rata-rata / p95) | *Parity* dengan Python (1.000 URL) |
|:---|:---:|:---:|:---:|:---:|
| **Random Forest** | 123,7 ms | 1,23 ms / 2,3 ms | 0,32 ms / 0,5 ms | **100%** (`maks \|Δp\| ≤ 0,0001 pp`) |
| **XGBoost** | 251,6 ms | 1,12 ms / 1,6 ms | 0,39 ms / 0,6 ms | **100%** (`maks \|Δp\| = 0,0000 pp`) |
| **CatBoost** | 137,3 ms | **0,98 ms / 1,5 ms** | **0,27 ms / 0,4 ms** | **100%** (`maks \|Δp\| = 0,0000 pp`) |

- **Memori & CPU dari waktu ke waktu (`monitor_extension.py`, dicatat tiap 0,5 detik):** memori *idle* rata-rata `32,5–35,2 MB` (`37,5 MB` pada pembacaan tunggal Chrome Task Manager, target `< 50 MB`), naik ke puncak `98,5–110,6 MB` saat model pertama kali dimuat (`131,5 MB` saat pergantian model di Task Manager, target `< 150 MB`), lalu stabil di `78,7–92,2 MB` dan dilepas kembali `30,5–31,0 detik` setelah pemindaian terakhir ketika Chrome menghentikan *service worker* Manifest V3. CPU melonjak sesaat ke `60–97%` dari satu inti (`≤ ±1 detik`, setara `≤ 8%` kapasitas prosesor 12 *thread*) saat inisialisasi model, dan turun ke `≤ 12,9%` pada pemindaian *warm* berikutnya.
- **Ukuran paket ekstensi (P-04):** `6,2 MB` terkompresi ZIP (`24,3 MB` di disk, termasuk *binary* WASM ONNX Runtime Web; target `< 30 MB`).

### 3. Kesenjangan Generalisasi, Ablasi *Shortcut*, dan Uji Eksternal

Indikasi awal dari uji terbatas pada 25 URL PhishTank aktif + 25 URL *legitimate* ([`realworld_test/realworld_report.md`](realworld_test/realworld_report.md)) diperiksa secara sistematis melalui **protokol uji eksternal yang ditetapkan sebelum pengumpulan data** ([`external_500/PROTOCOL.md`](external_500/PROTOCOL.md)): **1.000 URL *legitimate*** dari 5 rentang peringkat Tranco dan **500 URL *phishing*** terverifikasi dari PhishTank yang dibekukan sebelum dinilai ([`external_500/external_report.md`](external_500/external_report.md)).

Perbandingan model dasar melalui jalur ekstensi pada ambang batas yang sama (**ambang deteksi ekstensi: skor `> 60%`**):

| Model Dasar | Recall (*Test Set*) | FPR (*Test Set*) | Recall Eksternal (500 PhishTank)* | FPR Eksternal (1.000 Tranco) | ROC-AUC Eksternal |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Random Forest** | 87,41% | 0,0000% | 1,0% / 14,0% | 0,5% | 0,495 |
| **XGBoost** | 98,02% | 0,1128% | 30,6% / 46,0% | 25,1% | 0,536 |
| **CatBoost** | 98,22% | 0,0202% | 30,2% / 49,2% | 34,3% | 0,553 |

*\*Dua skenario: varian browser (URL http dianggap beralih ke https) / sesuai daftar (string asli dari feed). Keduanya bukan batas bawah dan batas atas.*

Rantai bukti dari analisis diagnostik dan ablasi:
1. **Bukan masalah pemilihan ambang batas:** analisis *post-hoc* menunjukkan ROC-AUC eksternal hanya `0,495–0,553` dan *recall* tertinggi yang mungkin dicapai pada `FPR ≤ 2%` hanya **2,4%–3,0%** ([`external_posthoc/posthoc_report.md`](external_posthoc/posthoc_report.md)).
2. **Dua *shortcut* utama pada *dataset* pelatihan:** `0,00%` URL *legitimate* memakai `http://` (vs `93,79%` *phishing*), dan `99,80%` URL *legitimate* berawalan `www.` (vs `13,04%` *phishing*). Mengganti `https://` menjadi `http://` membalik keputusan Random Forest pada **498 dari 500 domain**, sedangkan ketiadaan `www.` memicu hampir seluruh *false positive* eksternal XGBoost (`44,3%` tanpa `www.` vs `3,4%` dengan `www.`) dan CatBoost (`64,6%` vs `0,0%`).
3. **Ablasi 7 konfigurasi fitur:** menghapus skema dan `www.` dari *string* URL sebelum pelatihan menurunkan *recall* *test set* menjadi `31,72%` (RF), `84,06%` (XGBoost), dan `75,47%` (CatBoost) ([`ablation_results/ablation_report.md`](ablation_results/ablation_report.md)). Pada daftar eksternal, *recall* XGBoost tanpa skema dan `www.` naik menjadi `56,8%` (uji McNemar `p < 0,000001`), tetapi FPR-nya masih `18,0%` (`11,5%` pada CatBoost), dan kandidat Random Forest tanpa skema dan `www.` memang lolos syarat FPR tetapi *recall*-nya hanya naik `0,4` poin (`p = 0,6875`), sehingga tidak ada kandidat yang lolos aturan penerapan protokol (`FPR terdeteksi ≤ 2%`, `FPR diblokir ≤ 1%`, dan kenaikan *recall* `≥ 10 pp`).
4. ***Shortcut* yang tersisa & *n-gram* karakter:** setelah skema dan `www.` dihapus, ketimpangan TLD pada data latih (`76,8%` *legitimate* berakhiran `.com` vs `48,8%` *phishing*) masih mendorong FPR tinggi pada domain non-`.com` ([`external_posthoc/posthoc_report.md`](external_posthoc/posthoc_report.md)). Penambahan TF-IDF *n-gram* karakter (3–5 karakter) pada *host* juga tidak mengatasi masalah ini dan justru mempelajari ulang *shortcut* `www.` ketika awalan dipertahankan ([`ablation_char_results/external_exploratory.md`](ablation_char_results/external_exploratory.md)).

---

## Peta Struktur Repositori

Seluruh skrip dijalankan **dari direktori *root* repositori**. Tiga modul inti (`features.py`, `sampling.py`, `ml_pipelines.py`) ditempatkan di *root* agar kompatibel dengan jalur modul pada artefak `.pkl`.

```
Tugas Akhir/
│
├── phishingdetectorExt/             # Paket Chrome Extension (Manifest V3, v3.4)
│   ├── manifest.json                # Konfigurasi MV3, permissions & CSP WebAssembly
│   ├── background.js                # Service worker: sesi ONNX, intersepsi navigasi, message API
│   ├── utils.js                     # Ekstraksi fitur leksikal & pra-pemrosesan PCA di JavaScript
│   ├── popup.html / popup.js        # Antarmuka pemindaian manual, pemilih model & whitelist
│   ├── content.js                   # Banner peringatan & modal rincian (skor 60%–80%)
│   ├── blocked.html / blocked.js    # Halaman blokir (> 80%) dengan session bypass satu kali
│   ├── bench.html / bench.js        # Benchmark latensi & paritas 1.000 URL di dalam browser
│   ├── phishing_{rf,xgb,catboost}.onnx        # Tiga model ONNX yang di-deploy (dilacak git)
│   ├── tfidf_data*.json, xgb_preprocessing.json # Kamus TF-IDF & parameter Scaler/PCA
│   └── libs/                        # Binary ONNX Runtime Web (WASM & WASM-SIMD)
│
├── features.py                      # Sumber kebenaran tunggal ekstraksi fitur di Python
├── sampling.py                      # Protokol data: pembersihan, split 80/20 (seed 42) & validasi 10%
├── ml_pipelines.py                  # Definisi pipeline & hyperparameter tetap RF dan XGBoost
│
├── Catboost/                        # Pelatihan CatBoost, pelepasan ZipMap ONNX & verifikasi paritas
├── Xgboost/                         # Skrip pencarian hyperparameter awal di Colab (provenans)
├── hybrid/test_hybrid.py            # Utilitas uji interaktif URL tunggal untuk berkas RF (.pkl)
├── export_to_web.py                 # Ekspor RF (.pkl) → ONNX + tfidf_data.json
├── export_xgb_onnx.py, xgb_export.py # Ekspor XGBoost (.pkl) → ONNX + JSON preprocessing
│
├── benchmark_sampling.py            # Eksperimen undersampling vs full dataset
├── benchmark_all_models.py          # Perbandingan PKL vs ONNX pada test set bersama
├── benchmark_deployed_latency.py    # Pengukuran latensi jalur penuh & model-only di Python
├── benchmark_memory.py              # Pengukuran memori RSS proses Python
├── benchmark_browser.py             # Pencocokan keluaran bench.html browser terhadap Python
├── monitor_extension.py             # Perekaman deret waktu memori & CPU proses ekstensi Chrome
├── benchmark_ablation.py            # Eksperimen ablasi skema, www., kelompok fitur & n-gram karakter
│
├── analyze_dataset_split.py         # Analisis tumpang tindih host & distribusi awalan per kelas
├── analyze_feature_importance.py    # Peringkat bobot fitur RF (MDI) dan XGBoost
├── analyze_catboost_importance.py   # Peringkat bobot fitur CatBoost (PredictionValuesChange)
├── analyze_thresholds.py            # Sensitivitas ambang batas keputusan operasional (0,6–0,9)
├── analyze_vocab_size.py            # Pengaruh ukuran kosakata TF-IDF (500–5.000 token) pada RF
├── analyze_overfitting.py           # Pemeriksaan kinerja & kurva log-loss data latih vs data uji
├── run_realworld_test.py            # Validasi awal pada 25 URL PhishTank + 25 URL legitimate
├── explore_char_external.py         # Penilaian eksploratif lengan n-gram karakter pada daftar eksternal
├── analyze_external_posthoc.py      # Analisis post-hoc: ROC-AUC, selang kepercayaan, TLD & ambang batas
├── analyze_audit_checks.py          # Irisan data tuning awal dengan test set & sensitivitas token kosong
├── make_thesis_figures.py           # Pembangkit grafik laporan ke docs/figures/
│
├── sampling_results/                # Laporan JSON/MD studi sampling, latensi, memori, bobot, overfitting
├── ablation_results/                # Laporan 7 konfigurasi ablasi skema, www. & kelompok fitur
├── ablation_char_results/           # Laporan 4 konfigurasi ablasi n-gram karakter & uji eksploratif
├── external_500/                    # Uji eksternal: PROTOCOL.md, frozen/ URL lists, scorer & audit/
├── external_posthoc/                # Laporan analisis post-hoc uji eksternal
├── realworld_test/                  # Data & laporan validasi awal 25/25 URL
├── browser_bench/                   # Laporan latensi browser, panduan P-02/P-03, tangkapan layar & timeseries/
├── docs/                            # Laporan PKL vs ONNX, sumber angka naskah, catatan ekstensi & figures/
├── tests/                           # Suite uji otomatis: paritas fitur (pytest) & navigasi (node --test)
│
├── MODELS.md                        # Daftar resmi artefak model, ukuran berkas & checksum SHA-256
├── URL dataset.csv                  # Dataset Mendeley 2024 (450.176 baris)
└── README.md                        # Dokumen ini
```

> **Catatan Pelacakan Git:** Berkas ONNX dan JSON yang dipasang di `phishingdetectorExt/`, seluruh laporan `.md`/`.json`, serta daftar URL beku di `external_500/frozen/` dilacak oleh Git. Berkas `.pkl` hasil pelatihan di `sampling_results/`, `ablation_results/`, dan `ablation_char_results/` dikecualikan melalui `.gitignore` karena berukuran besar dan dapat dibuat ulang dengan langkah di bawah.

---

## Panduan Reproduksi Eksperimen

### 1. Lingkungan & Pengujian Unit Cepat
Eksperimen dijalankan pada **Python 3.10** (Anaconda) dengan `numpy 1.23.5`, `scikit-learn 1.2.1`, `xgboost 3.0.2`, `catboost 1.2.10`, `onnx 1.20.0`, `onnxruntime 1.23.2`, `skl2onnx 1.19.1`, dan `onnxmltools 1.16.0` (versi `numpy` dan `scikit-learn` perlu dipertahankan jika memuat berkas `.pkl` lokal; lihat [`MODELS.md`](MODELS.md)):

```bash
pip install numpy==1.23.5 pandas==2.1.4 scikit-learn==1.2.1 xgboost==3.0.2 catboost==1.2.10 onnx onnxruntime skl2onnx onnxmltools joblib psutil matplotlib pytest
```

Verifikasi paritas fitur Python↔JS dan logika *service worker* ekstensi (berjalan dalam beberapa detik tanpa perlu melatih model):

```bash
pytest tests/test_features_parity.py
node --test tests/extension_navigation.test.mjs
```

### 2. Melatih Ulang & Mengekspor Model (Protokol Bersama `sampling.py`)
Selalu arahkan keluaran ke folder baru (`--outdir`) agar laporan dan artefak resmi di `sampling_results/` tidak tertimpa:

```bash
# 1. Latih CatBoost (varian full & undersampled, 300 iterasi)
python Catboost/train_catboost.py --iterations 300 --outdir hasil_baru

# 2. Latih Random Forest & XGBoost (full & undersampled, ± 8 menit) + cetak laporan 6 varian
python benchmark_sampling.py --outdir hasil_baru --force-retrain

# 3. Ekspor varian full ke format ONNX + JSON untuk ekstensi
python export_to_web.py --model hasil_baru/rf_full.pkl --outdir hasil_baru --onnx-name phishing_rf.onnx --tfidf-name tfidf_data.json
python export_xgb_onnx.py --pkl hasil_baru/xgb_full.pkl --outdir hasil_baru
```

*(Random Forest kini menggunakan `random_state=42`; berkas `phishing_rf.onnx` yang di-deploy pada ekstensi dilatih sebelum seed tersebut ditetapkan, sehingga pelatihan ulang menghasilkan metrik yang sangat dekat tetapi checksum SHA-256 yang berbeda.)*

### 3. Menjalankan *Benchmark* & Analisis
Setelah artefak `.pkl` tersedia di `sampling_results/` (atau jalankan skrip yang hanya membaca ONNX yang sudah di-*deploy*):

```bash
# Evaluasi model dasar, efisiensi komputasi & analisis in-distribution
python benchmark_all_models.py --protocol common --rf-pkl sampling_results/rf_full.pkl --xgb-pkl sampling_results/xgb_full.pkl
python benchmark_deployed_latency.py
python benchmark_memory.py
python analyze_feature_importance.py
python analyze_thresholds.py
python analyze_dataset_split.py
python analyze_vocab_size.py
python analyze_overfitting.py

# Validasi awal 25/25, ablasi fitur & evaluasi pada daftar eksternal beku
python run_realworld_test.py
python benchmark_ablation.py --outdir ablation_baru
python external_500/score_external.py
python explore_char_external.py
python analyze_external_posthoc.py

# Buat ulang grafik naskah dari berkas JSON laporan
python make_thesis_figures.py
```

Untuk pengujian langsung di *browser* Chrome:
- **Latensi & Paritas (P-01):** buka `chrome-extension://<ID_EKSTENSI>/bench.html`, unduh berkas JSON hasilnya, lalu jalankan `python benchmark_browser.py --json <berkas_hasil.json>`.
- **Memori & CPU dari Waktu ke Waktu (P-02 / P-03):** lihat prosedur manual di [`browser_bench/GUIDE_P-02_P-03.md`](browser_bench/GUIDE_P-02_P-03.md) atau rekam proses ekstensi secara otomatis dengan `python monitor_extension.py --list` lalu `python monitor_extension.py --model rf --pid <PID>`.
