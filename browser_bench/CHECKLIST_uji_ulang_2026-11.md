# Checklist uji ulang ekstensi pada build sekarang (November 2026)

**Mengapa diulang:** uji fungsional, Gambar 4.1–4.2, dan empat baris pertama Tabel 4.6 di naskah
diukur pada 21 September 2026 pada build dua model (lihat `manual_findings.md`). Naskah
menyajikannya sebagai build sekarang (tiga model). Uji ulang ini juga mengisi tabel black-box
yang dijanjikan Subbab 3.2.3.11.

**Yang tidak perlu diulang:** P-01 (latensi, `bench.html`). Itu sudah diukur pada build tiga
model pada 29 September 2026 dan berkas model tidak berubah sejak itu.

**Perkiraan waktu:** 20–25 menit. Semua langkah memakai URL aman (`example.com` adalah domain
contoh milik IANA). Tidak ada langkah yang membuka situs phishing.

Simpan tangkapan layar ke `browser_bench/screenshots/2026-11/` dengan nama berkas yang tertulis
di tiap langkah. Tangkapan lama di `screenshots/` jangan ditimpa.

---

## 0. Persiapan

- [x] Satu jendela Chrome saja, tab lain ditutup.
- [x] Buka `chrome://version`, catat versi Chrome: `__________` 157.0.8103.51 
- [x] Buka `chrome://extensions` → klik ⟳ (reload) pada **Phishing Detector**. Pastikan versinya 3.4.
- [x] **Jangan** buka DevTools "service worker" sampai Bagian C (DevTools menahan worker tetap hidup dan mengubah angka memori).
- [x] Buka popup → tab **Whitelist** → pastikan daftar kosong (hapus `example.com` bila ada).
- [x] Di popup pilih model **Random Forest**, lalu tutup popup.

---

## A. Memori dan CPU (P-02 / P-03) lewat Chrome Task Manager

Buka Task Manager dengan `Shift+Esc`. Baris yang dicatat: **"Extension: Phishing Detector (RF + XGBoost + CatBoost)"**,
kolom **Memory footprint** dan **CPU**. Tangkapan layar cukup memuat baris itu beserta judul kolom.

| No | Kondisi | Cara | Memori (K) | CPU (%) | Berkas |
|---|---|---|---|---|---|
| A1 | Idle setelah dimuat | Setelah reload: buka popup sekali, tutup, tunggu angka stabil (±10 detik) | 38,384 | 0.0 | `a1_idle.png` |
| A2 | Setelah pemindaian halaman legitimate (RF) | Buka `https://www.youtube.com/` → popup → **Scan Current Tab** | 90,368 | 2.5 | `a2_scan_legit_rf.png` |
| A3 | Pergantian model (inisialisasi) | Di popup ganti **Random Forest → XGBoost**; tangkap layar saat CPU melonjak (ulangi RF ⇄ XGB bila terlewat, pakai angka tertinggi) | 134,684 | 29.6 | `a3_model_switch.png` |
| A4 | Tiga model dimuat | Ganti berurutan **XGBoost → CatBoost → Random Forest**, tunggu "ready" tiap kali, tutup popup | 113,792 | 24 | `a4_three_models.png` |
| A5 | Pemindaian halaman legitimate dengan CatBoost | Pilih **CatBoost** → di tab YouTube klik **Scan Current Tab**; tangkap memori dan CPU sekaligus | 123,280 | 28.5 | `a5_scan_catboost.png` |
| A6 | Halaman blokir terbuka | Diambil pada langkah BB-06 di bawah: baris **"⚠ Blocked"** (proses terpisah) dan baris ekstensi | 93,220 | 1.3 | `a6_blocked_page.png` |

Target Bab III: idle < 50 MB, puncak < 150 MB, lonjakan CPU < 30%. Angka K dari Task Manager
akan dikonversi ke MB (÷ 1.024) seperti pada Tabel 4.6; cukup salin angka K apa adanya.

---

## B. Uji fungsional (black-box)

Skor harapan di bawah dihitung pada 15 November 2026 dari berkas ONNX yang dipasang, lewat
jalur fitur yang sama dengan ekstensi. Bila skor di layar berbeda lebih dari 0,1, catat angkanya.

| No | Kasus uji | Langkah | Hasil yang diharapkan | Hasil (✓/✗ + catatan) | Berkas |
|---|---|---|---|---|---|
| BB-01 | Pemindaian otomatis, URL aman | Model **Random Forest**. Buka `https://www.example.com/` | Halaman terbuka normal, tanpa banner dan tanpa blokir (RF 9,0%) | ✓| `bb01_safe.png` |
| BB-02 | Banner peringatan (60% < skor ≤ 80%) | Model **Random Forest**. Buka `https://example.com/recovery-customer-login.php` | Banner oranye di atas halaman, "70.0% phishing probability" | ✓| `bb02_banner.png` |
| BB-03 | Tombol **Details** dan **Dismiss** pada banner | Klik **Details**, tutup modal dengan **Continue**, lalu klik **Dismiss** | Modal menampilkan URL dan skor; banner hilang setelah Dismiss |✓ | `bb03_details.png` |
| BB-04 | **Trust Site** dari banner | Muat ulang halaman BB-02 → klik **Trust Site** → muat ulang lagi | Banner berubah hijau "Site Added to Whitelist"; setelah dimuat ulang tidak ada banner; `example.com` muncul di popup → Whitelist | ✓| `bb04_trust_banner.png` |
| BB-05 | Hapus dari whitelist | Popup → **Whitelist** → hapus `example.com` → muat ulang halaman BB-02 | Banner muncul kembali |✓ | — |
| BB-06 | Halaman blokir (skor > 80%) | Model **XGBoost**. Buka `https://example.com/recovery-customer-login.php` | Tab dialihkan ke halaman blokir; URL dan skor 100.0% tampil. **Ambil juga A6 di sini.** |✓ | `bb06_blocked.png` |
| BB-07 | Tombol **Go Back** | Di halaman blokir klik **Go Back** | Kembali ke halaman sebelumnya |✓ | — |
| BB-08 | Tombol **Continue** (sekali pakai) | Ulangi BB-06 → **Continue** → konfirmasi dialog → setelah halaman terbuka, buka URL yang sama sekali lagi | Kunjungan pertama diloloskan; kunjungan kedua diblokir lagi |✓ | `bb08_continue.png` |
| BB-09 | **Trust Site** dari halaman blokir | Di halaman blokir klik **Trust Site** → **Continue to Site** → buka URL yang sama lagi | Tajuk hijau "Site Trusted"; URL terbuka tanpa blokir. **Setelah itu hapus `example.com` dari whitelist.** |✓ | `bb09_trust_blocked.png` |
| BB-10 | Whitelist statis bawaan | Model **XGBoost**. Buka `https://github.com/recovery-customer-login.php` (halaman 404 GitHub) | Tidak diblokir dan tanpa banner, walaupun URL yang sama di luar whitelist diblokir |✓ | `bb10_static_whitelist.png` |
| BB-11 | Pergantian model dan pemindaian manual | Di tab `https://example.com/recovery-customer-login.php` (lewati blokir dengan Continue bila perlu, atau pakai tab BB-02): popup → pilih tiap model → **Scan Current Tab** | RF: SUSPICIOUS 70,0%; XGBoost: PHISHING 100,0%; CatBoost: PHISHING 99,6%; nama model tampil di hasil |✓ | `bb11_popup_rf.png`, `bb11_popup_xgb.png`, `bb11_popup_catboost.png` |
| BB-12 | Pilihan model tersimpan | Pilih **CatBoost** → `chrome://extensions` → reload ekstensi → buka popup | Popup masih menampilkan CatBoost | ✓| — |
| BB-13 | Blokir dengan CatBoost | Model **CatBoost**. Buka `https://example.com/recovery-customer-login.php` | Halaman blokir, skor 99.6% |✓ | `bb13_blocked_catboost.png` |

Catatan:
- BB-11 paling mudah dikerjakan dengan model **Random Forest** aktif saat membuka URL (hanya banner, tidak dialihkan), lalu berganti model di popup.
- Setelah selesai, kembalikan model ke **Random Forest** dan pastikan whitelist kosong.

---

## C. Opsional

- [x] **Bukti tanpa permintaan jaringan pada jalur deteksi.** `chrome://extensions` → klik tautan **service worker** → tab **Network** → kunjungi 3 situs. Harapan: hanya permintaan `chrome-extension://…` (berkas model dan JSON). Berkas: `c1_network_sw.png`.
- [ ] **Satu URL phishing aktif dari PhishTank** seperti uji 21 September. Ini keputusan Anda; langkah ini tidak diperlukan untuk tabel black-box karena BB-06 dan BB-13 sudah menguji jalur blokir dengan URL aman.

---

## D. Yang perlu dikirim kembali

1. Versi Chrome dari langkah 0.
2. Berkas ini dengan kolom Memori, CPU, dan Hasil terisi (atau cukup sebutkan angkanya di obrolan).
3. Tangkapan layar di `browser_bench/screenshots/2026-11/`.

Setelah itu `manual_findings.md`, Tabel 4.6, Gambar 4.1–4.2, dan tabel black-box baru di Subbab 4.5 diperbarui dari bahan ini.
