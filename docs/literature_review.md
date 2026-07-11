# Literature Review: Transfer Learning for Cross-Region EEW
## Strategi Optimal untuk Model SWIFT (Taiwan → Indonesia)

> [!NOTE]
> Studi literatur ini disusun dari **79 paper unik** hasil pencarian arXiv API dan berbagai sumber web ilmiah. Paper yang dirujuk telah difilter berdasarkan relevansi langsung terhadap permasalahan kita: **mentransfer pengetahuan seismik dari jaringan sensor padat (Taiwan, ~39 stasiun/event) ke jaringan sensor jarang (Indonesia, ~8 stasiun/event) menggunakan arsitektur Deep Learning.**

---

## 1. Permasalahan Inti (Problem Statement)

Model SWIFT kita menghadapi tantangan **Domain Adaptation** yang sangat spesifik:

| Aspek | Taiwan (Source) | Indonesia (Target) |
|:---|:---|:---|
| Jumlah data | Banyak (~2000+ event) | Sedikit (~700 event) |
| Kepadatan stasiun | Padat (~39 sta/event) | Jarang (~8 sta/event) |
| Rezim tektonik | Subduksi + Collision | Subduksi kompleks multi-segmen |
| Kedalaman dominan | Shallow-Intermediate | Shallow-Deep (hingga 600 km) |
| Cakupan magnitudo besar | Cukup representatif | Sangat sedikit (imbalanced) |

Pertanyaan kunci: **Metode transfer learning mana yang paling tepat untuk kondisi ini?**

---

## 2. Taksonomi Metode Transfer Learning

Berdasarkan sintesis literatur, terdapat **5 kategori utama** strategi TL yang relevan:

```mermaid
graph TD
    A["Transfer Learning\nStrategies"] --> B["1. Direct\nFine-Tuning"]
    A --> C["2. Gradual\nUnfreezing"]
    A --> D["3. Surgical\nFine-Tuning"]
    A --> E["4. Domain Adversarial\nTraining (DANN)"]
    A --> F["5. Physics-Informed\nTransfer"]
    
    B --> B1["Full FT"]
    B --> B2["Head-Only FT"]
    C --> C1["Layer-by-layer"]
    C --> C2["Discriminative LR"]
    D --> D1["SpotTUnet"]
    D --> D2["Selective layers"]
    E --> E1["Gradient Reversal"]
    E --> E2["Domain Discriminator"]
    F --> F1["PINN Constraints"]
    F --> F2["Soft Monotonicity"]
```

---

## 3. Paper Kunci dan Temuan Utama

### 3.1 Transfer Learning Spesifik Gempa Bumi

#### ⭐ Saeednejad & Padgett (2026) — *Bridging Data Gaps in Structural Fragility Modeling through Transfer Learning*
- **arXiv:** [2606.18567](https://arxiv.org/abs/2606.18567)
- **Temuan kunci:** Membandingkan 4 strategi TL (instance-based, parameter-based, hierarchical Bayesian, multi-source) untuk adaptasi seismik antar domain. **Naive direct transfer gagal** ketika domain shift signifikan, tetapi **parameter-based TL dengan fine-tuning selektif** berhasil bahkan dengan data target sangat sedikit.
- **Implikasi SWIFT:** Kita tidak boleh sekadar menggabungkan data Taiwan+Indonesia dan berharap model otomatis generalize. Perlu strategi adaptasi bertahap.

#### ⭐ Nasim et al. (2020) — *Seismic Facies Analysis: A Deep Domain Adaptation Approach*
- **arXiv:** [2011.10510](https://arxiv.org/abs/2011.10510)
- **Temuan kunci:** Menerapkan **Unsupervised Deep Domain Adaptation (DDA)** untuk data seismik. Model yang dilatih di satu domain seismik gagal total di domain lain, tetapi DDA memperbaiki akurasi secara signifikan tanpa label di domain target.
- **Implikasi SWIFT:** Teknik DDA bisa diaplikasikan karena data Indonesia kita memiliki label (supervised), yang seharusnya memberikan hasil lebih baik dari unsupervised.

#### ⭐ Münchmeyer et al. (2021) — *TEAM: Transformer Earthquake Alerting Model*
- **Sumber:** Web search (Nature Communications)
- **Temuan kunci:** TEAM menunjukkan bahwa integrasi data dari **region yang berbeda** (Jepang + Italia) melalui transfer learning dapat mengurangi **systematic underestimation** untuk gempa besar. Arsitektur Transformer memungkinkan jumlah stasiun yang bervariasi.
- **Implikasi SWIFT:** Arsitektur Set Transformer (ISAB) kita sudah mengikuti paradigma ini. Kunci keberhasilannya ada pada **strategi fine-tuning**, bukan arsitektur.

#### Zhao et al. (2026) — *Parameter-Efficient Adaptation for Seismic Data*
- **arXiv:** [2605.10953](https://arxiv.org/abs/2605.10953)
- **Temuan kunci:** **Parameter-efficient fine-tuning** (mirip LoRA) pada model pre-trained untuk data seismik menunjukkan bahwa hanya perlu mengupdate **<5% parameter** untuk adaptasi cross-domain yang efektif.
- **Implikasi SWIFT:** Bisa diterapkan dengan hanya fine-tune head MDN dan beberapa layer terakhir transformer.

---

### 3.2 Strategi Fine-Tuning Optimal

#### ⭐⭐ Lee et al. (2022) — *Surgical Fine-Tuning Improves Adaptation to Distribution Shifts* (ICLR 2023)
- **arXiv:** [2210.11466](https://arxiv.org/abs/2210.11466)
- **Temuan kunci kritis:**
  - Jika domain shift berupa **"corruption"** (noise, site effects, instrument response) → **fine-tune early layers** (CNN encoder)
  - Jika domain shift berupa **"semantic"** (rezim tektonik berbeda) → **fine-tune later layers** (transformer + MDN head)
  - **Selective layer tuning secara konsisten mengalahkan full fine-tuning** pada dataset target yang kecil
- **Implikasi SWIFT:** Domain shift Taiwan→Indonesia adalah **campuran keduanya** (noise berbeda + tektonik berbeda). Rekomendasi: **Gradual Unfreezing dari atas ke bawah** untuk menangani kedua jenis shift.

#### ⭐ Zakazov et al. (2021) — *SpotTUnet: Anatomy of Domain Shift Impact on U-Net Layers*
- **arXiv:** [2107.04914](https://arxiv.org/abs/2107.04914)
- **Temuan kunci:** Metode otomatis mengidentifikasi layer mana yang paling terpengaruh domain shift. Bekerja dengan **data target sangat sedikit**.
- **Implikasi SWIFT:** Bisa dipakai sebagai diagnostik untuk menentukan apakah domain shift Taiwan→Indonesia lebih banyak di level fitur rendah (CNN) atau fitur tinggi (Transformer).

#### Jie et al. (2022) — *ConFiT: Alleviating Representational Shift*
- **arXiv:** [2204.10535](https://arxiv.org/abs/2204.10535)
- **Temuan kunci:** **Cross-convolution batch normalization** mencegah catastrophic forgetting saat fine-tuning. Kritis ketika model Taiwan harus tetap valid untuk validasi.

#### Ostyakov et al. (2019) — *Adapting CNNs for Geographical Domain Shift*
- **arXiv:** [1901.06345](https://arxiv.org/abs/1901.06345)
- **Temuan kunci:** Untuk geographical domain shift, **fine-tuning hanya last layer** dari ensemble sudah cukup efektif dengan dataset target kecil.

---

### 3.3 Few-Shot & Meta-Learning untuk Data Langka

#### ⭐ Narwariya et al. (2019) — *Meta-Learning for Few-Shot Time Series Classification*
- **arXiv:** [1909.07155](https://arxiv.org/abs/1909.07155)
- **Temuan kunci:** Meta-learning agent dilatih pada diverse time-series tasks, lalu cepat beradaptasi ke task baru dengan sedikit contoh. Triplet loss handling class imbalance.
- **Implikasi SWIFT:** Bisa digunakan untuk klasifikasi MMI Indonesia dengan sangat sedikit contoh gempa besar.

#### Iwata et al. (2020) — *Few-shot Learning for Time-series Forecasting*
- **arXiv:** [2009.14379](https://arxiv.org/abs/2009.14379)
- **Temuan kunci:** RNN + attention untuk prediksi time-series few-shot. Attention mechanism memilih pola relevan dari sedikit contoh.

---

### 3.4 Physics-Informed Transfer Learning

#### Patil et al. (2026) — *Loss Smoothing for Stable Adaptation Under Distribution Shift*
- **arXiv:** [2607.00634](https://arxiv.org/abs/2607.00634)
- **Temuan kunci:** **Gradual transition** antara source objective (Taiwan) dan target objective (Indonesia) mencegah destructive forgetting. Divalidasi lintas supervised shifts, vision adaptation, dan RL.
- **Implikasi SWIFT:** Loss function kita bisa didesain dengan **warm-up phase** yang gradual beralih dari Taiwan-dominated ke Indonesia-focused.

#### Doumèche et al. (2024) — *Physics-informed Kernel Learning*
- **arXiv:** [2409.13786](https://arxiv.org/abs/2409.13786)
- **Temuan kunci:** Integrasi PDE physics ke dalam ML memberikan jaminan konvergensi. Physics constraints meningkatkan generalisasi.
- **Implikasi SWIFT:** Soft-PINN Monotonicity constraints kita (∂PGA/∂Distance < 0, ∂PGA/∂Mw > 0) sudah mengikuti paradigma ini dan berfungsi sebagai **regularizer universal** yang membantu transfer lintas domain.

---

## 4. Sintesis: Strategi Mana yang Paling Tepat untuk SWIFT?

Berdasarkan seluruh literatur yang dikaji, berikut adalah **pemetaan kesesuaian** setiap metode terhadap karakteristik masalah kita:

| Metode | Data Sedikit | Sensor Sparse | Domain Shift | Physics | **Skor** |
|:---|:---:|:---:|:---:|:---:|:---:|
| Full Fine-Tuning | ❌ Overfitting | ✅ | ❌ Forgetting | — | ⭐⭐ |
| Head-Only Fine-Tuning | ✅ | ✅ | ❌ Insufficient | — | ⭐⭐⭐ |
| **Gradual Unfreezing + Discriminative LR** | ✅✅ | ✅ | ✅✅ | — | ⭐⭐⭐⭐ |
| Domain Adversarial (DANN) | ✅ | ⚠️ Kompleks | ✅✅ | — | ⭐⭐⭐ |
| **Surgical FT (Lee et al.)** | ✅✅ | ✅ | ✅✅ | — | ⭐⭐⭐⭐ |
| **PIDL + Gradual Unfreezing** | ✅✅✅ | ✅✅ | ✅✅ | ✅✅✅ | ⭐⭐⭐⭐⭐ |

---

## 5. ⭐ Rekomendasi Final: **Two-Phase Physics-Informed Gradual Unfreezing**

> [!IMPORTANT]
> Berdasarkan sintesis dari seluruh literatur, metode yang **paling sesuai** untuk model SWIFT kita adalah **Two-Phase Physics-Informed Gradual Unfreezing** — sebuah pendekatan hibrida yang menggabungkan kekuatan beberapa metode terbaik sekaligus.

### Phase 1: Pre-training pada Seluruh Data (Taiwan + Indonesia)
```
┌─────────────────────────────────────────────────┐
│  Data: 100% Taiwan + 80% Indonesia (non-2023)   │
│  Epochs: 60-80                                  │
│  LR: 5e-4 (uniform)                             │
│  Loss: MDN NLL + Soft-PINN + Classification     │
│  Synthetic Sparsification: ON (untuk Taiwan)     │
│  Tujuan: Belajar representasi seismik universal  │
└─────────────────────────────────────────────────┘
```

### Phase 2: Gradual Unfreezing pada Data Indonesia
```
┌─────────────────────────────────────────────────┐
│  Data: HANYA 80% Indonesia (non-2023)            │
│  Epochs: 20-40                                   │
│                                                  │
│  Step 1 (Epoch 1-10):                            │
│    🔒 Freeze CNN Encoder + Transformer           │
│    🔓 Unfreeze MDN Head + Classifier Head only   │
│    LR: 1e-4                                      │
│                                                  │
│  Step 2 (Epoch 11-20):                           │
│    🔒 Freeze CNN Encoder                         │
│    🔓 Unfreeze Transformer + Heads               │
│    LR: CNN=0, Transformer=5e-5, Heads=1e-4       │
│                                                  │
│  Step 3 (Epoch 21-40):                           │
│    🔓 Unfreeze ALL layers                        │
│    LR: CNN=1e-5, Transformer=5e-5, Heads=1e-4    │
│    (Discriminative Learning Rate)                │
│                                                  │
│  Soft-PINN: TETAP aktif sebagai regularizer      │
│  Tujuan: Adaptasi spesifik ke geologi Indonesia  │
└─────────────────────────────────────────────────┘
```

### Mengapa Strategi Ini Optimal?

1. **Mencegah Catastrophic Forgetting** (Lee et al., 2022; Jie et al., 2022): Gradual unfreezing memastikan fitur seismik universal (gelombang-P, pola amplitude) yang dipelajari dari Taiwan tidak hilang saat fine-tuning.

2. **Mengatasi Data Langka** (Saeednejad & Padgett, 2026): Dengan membekukan mayoritas parameter di awal Phase 2, kita menghindari overfitting pada ~560 event Indonesia (80% dari ~700).

3. **Physics sebagai Regularizer Universal** (Doumèche et al., 2024; Patil et al., 2026): Soft-PINN constraints ($\frac{\partial PGA}{\partial D} < 0$ dan $\frac{\partial PGA}{\partial M_w} > 0$) berlaku di **semua rezim tektonik** — baik Taiwan maupun Indonesia. Ini menjadi "jembatan fisika" yang menstabilkan transfer.

4. **Discriminative Learning Rate** (fast.ai; Howard & Ruder, 2018): Layer yang lebih rendah (CNN) menyimpan fitur universal (frekuensi, amplitude) sehingga perlu LR sangat kecil. Layer yang lebih tinggi (Transformer, MDN) menyimpan fitur domain-specific sehingga perlu LR lebih besar untuk adaptasi.

5. **Synthetic Sparsification** sudah menjembatani gap sensor density di Phase 1, sehingga Phase 2 hanya perlu fokus pada adaptasi geologi/tektonik.

---

## 6. Alternatif yang Dipertimbangkan (dan Mengapa Ditolak)

| Alternatif | Alasan Ditolak |
|:---|:---|
| **DANN (Domain Adversarial)** | Terlalu kompleks untuk jumlah data kita; risiko training instability tinggi dengan MDN head; tidak cocok dengan arsitektur Set Transformer yang sudah handle variable stations |
| **Meta-Learning / Few-Shot** | Lebih cocok jika data Indonesia < 50 event; dengan ~700 event kita punya cukup data untuk supervised fine-tuning |
| **Full Fine-Tuning langsung** | Risiko catastrophic forgetting terlalu tinggi; terbukti inferior vs selective FT (Lee et al., ICLR 2023) |
| **Knowledge Distillation** | Memerlukan 2 model terpisah (teacher+student); overhead komputasi tidak justified untuk skala kita |
| **LoRA / Parameter-Efficient FT** | Lebih cocok untuk foundation model sangat besar (>100M params); SWIFT kita cukup kecil untuk gradual unfreezing standar |

---

## 7. Referensi Lengkap

### Sumber: arXiv API
Pencarian dilakukan menggunakan [arXiv API](https://info.arxiv.org/help/api/index.html). Silakan periksa lisensi masing-masing paper.

| # | Paper | arXiv ID |
|:--|:------|:---------|
| 1 | Saeednejad & Padgett (2026) — Bridging Data Gaps in Structural Fragility | [2606.18567](https://arxiv.org/abs/2606.18567) |
| 2 | Nasim et al. (2020) — Seismic Facies: Deep Domain Adaptation | [2011.10510](https://arxiv.org/abs/2011.10510) |
| 3 | Cai et al. (2025) — Knowledge Distillation + Domain Adaptation | [2506.22018](https://arxiv.org/abs/2506.22018) |
| 4 | Zhao et al. (2026) — Parameter-Efficient Seismic Adaptation | [2605.10953](https://arxiv.org/abs/2605.10953) |
| 5 | Guo et al. (2024) — Cross-Domain Foundation Model Adaptation | [2408.12396](https://arxiv.org/abs/2408.12396) |
| 6 | Xie (2024) — Deep Learning in Earthquake Engineering Review | [2405.09021](https://arxiv.org/abs/2405.09021) |
| 7 | Lee et al. (2022) — Surgical Fine-Tuning (ICLR 2023) | [2210.11466](https://arxiv.org/abs/2210.11466) |
| 8 | Zakazov et al. (2021) — SpotTUnet | [2107.04914](https://arxiv.org/abs/2107.04914) |
| 9 | Jie et al. (2022) — ConFiT | [2204.10535](https://arxiv.org/abs/2204.10535) |
| 10 | Ostyakov et al. (2019) — Geographical Domain Shift | [1901.06345](https://arxiv.org/abs/1901.06345) |
| 11 | Narwariya et al. (2019) — Meta-Learning Few-Shot TSC | [1909.07155](https://arxiv.org/abs/1909.07155) |
| 12 | Iwata et al. (2020) — Few-shot Time-Series Forecasting | [2009.14379](https://arxiv.org/abs/2009.14379) |
| 13 | Patil et al. (2026) — Loss Smoothing for Stable Adaptation | [2607.00634](https://arxiv.org/abs/2607.00634) |
| 14 | Doumèche et al. (2024) — Physics-informed Kernel Learning | [2409.13786](https://arxiv.org/abs/2409.13786) |
| 15 | Bunne et al. (2019) — Learning Across Incomparable Spaces (ICML) | [1905.05461](https://arxiv.org/abs/1905.05461) |
| 16 | Ross et al. (2018) — PhaseLink | [1809.02880](https://arxiv.org/abs/1809.02880) |

### Sumber: Web Search
| # | Sumber | Topik |
|:--|:-------|:------|
| W1 | Münchmeyer et al. — TEAM (Nature Comms) | Transformer EEW cross-region |
| W2 | Howard & Ruder (2018) — ULMFiT (fast.ai) | Gradual Unfreezing + Discriminative LR |
| W3 | Taiwan-Indonesia MOU (2023) | Kolaborasi BMKG-CWA |
| W4 | SATREPS Initiative | Japan-Indonesia EEW knowledge transfer |
