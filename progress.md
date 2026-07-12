# Laporan Progres Pelatihan dan Evaluasi Model SWIFT

Dokumen ini mencatat seluruh eksperimen model yang kita latih dalam proyek ini. Setiap model diberi penamaan berurutan (Model 1, Model 2, dst.) untuk melacak perkembangan arsitektur, parameter, dan performa evaluasinya secara teratur.

---

## Model 1: SWIFT v3 Baseline (Baseline Tanpa Masking)

- **Berkas Bobot:** `output/checkpoints/best_swift_model_final.pth`
- **Arsitektur Utama:** Multi-Scale 1D CNN Encoder + Enhanced Set Transformer + MDN Head & Classifier Head
- **Jumlah Fitur Metadata:** 14 fitur (koordinat stasiun, Vs30, Pd, CVAV, Tp, magnitudo, kedalaman, epdis, log_max_amp, Arias Intensity, GMPE prior, SNR).
- **Skema Pelatihan:**
  - Dilatih pada waveform penuh (30s) dan metadata penuh (30s).
  - **Tanpa time-masking** selama pelatihan (Phase 1 & Phase 2).
  - Prediksi PGA dilakukan secara absolut (langsung menebak nilai PGA log10 dari output MDN).

### Hasil Evaluasi (Data Test Indonesia 2023)

Evaluasi dilakukan menggunakan masking dinamis terstandarisasi untuk mensimulasikan early warning real-time (tanpa future data leakage):

| Warning Window (detik) | $R^2$ Regresi PGA | Akurasi MMI (Exact Match %) | Akurasi MMI (Within ±1 %) |
| :-------------------: | :---------------: | :-------------------------: | :-----------------------: |
|         3.0s          |      -3.1609      |            5.05%            |          14.70%           |
|         5.0s          |      -2.9736      |            8.39%            |          22.08%           |
|         7.0s          |      -2.7359      |           12.77%            |          29.99%           |
|         10.0s         |      -2.2592      |           23.34%            |          45.00%           |
|         13.0s         |      -1.7577      |           35.32%            |          59.57%           |
|         15.0s         |      -1.4642      |           41.50%            |          67.20%           |
|  30.0s (Waveform Penuh)|      0.7867       |           66.89%            |          97.45%           |

**Analisis Masalah:** Performa pada jendela pendek (3s - 15s) sangat buruk karena model belum pernah melihat data berskala kecil atau terpotong saat latihan, sehingga input masking dinamis dianggap *out-of-distribution*.

---

## Perbandingan Performa Antar Model

Tabel di bawah ini membandingkan kinerja antar model pada **Mask 7.0s** (target utama) dan **Mask 30.0s (Full Waveform)** pada Data Test Indonesia 2023.

| Nama Model | Deskripsi Perubahan Utama | $R^2$ PGA (7s) | Akurasi MMI (7s, ±1) | $R^2$ PGA (30s) | Akurasi MMI (30s, ±1) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Model 1** | SWIFT v3 Baseline (Tanpa Masking saat training) | -2.7359 | 29.99% | 0.7867 | 97.45% | Selesai |

*(Model berikutnya akan ditambahkan ke tabel ini setelah dilatih)*
