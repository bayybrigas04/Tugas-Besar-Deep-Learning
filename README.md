# Emotion Recognition Model using Product Review from Indonesia Marketplace (PRDECT-ID & IndoBERT)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-IndoBERT--base--p1-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/indobenchmark/indobert-base-p1)
[![IEEE COSITE 2023](https://img.shields.io/badge/Paper-IEEE%20COSITE%202023-00629B)](https://doi.org/10.1109/COSITE60233.2023.10249811)
[![YouTube](https://img.shields.io/badge/YouTube-Video%20Presentasi-FF0000?logo=youtube&logoColor=white)](https://youtu.be/me3q0_qC2bA)
[![Google Drive](https://img.shields.io/badge/Google%20Drive-Laporan%20Proyek-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1StOf3K-Skb-GovmaidUk_gsDzq_zWuGs?usp=drive_link)

Repositori **Tugas Besar Deep Learning** (Program Studi Teknik Informatika, Institut Teknologi Sumatera) yang mereplikasi paper rujukan **Richard et al. (2023)** untuk klasifikasi 5 emosi dasar Shaver pada ulasan produk marketplace Indonesia (**PRDECT-ID**), lalu mengembangkannya melalui tiga tahap *ablation study* berantai (**B0 → E1 → E2 → E3**) beserta evaluasi ***rollback* adaptif (`E3_E1c`)**.

> **Paper Rujukan:**  
> Richard, J. R. Andres, J. P. Soetandar, R. Sutoyo, & H. Riza (2023).  
> *Emotion Recognition Model using Product Review from Indonesia Marketplace.*  
> 2023 2nd International Conference on Computer System, Information Technology, and Electrical Engineering (COSITE), IEEE.  
> DOI: [`10.1109/COSITE60233.2023.10249811`](https://doi.org/10.1109/COSITE60233.2023.10249811)

> **Video Presentasi & Laporan:**  
> - **Video Presentasi (YouTube):** [https://youtu.be/me3q0_qC2bA](https://youtu.be/me3q0_qC2bA)  
> - **Laporan Proyek (Google Drive):** [Folder Laporan Google Drive](https://drive.google.com/drive/folders/1StOf3K-Skb-GovmaidUk_gsDzq_zWuGs?usp=drive_link)

---

## Daftar Isi

- [Ringkasan Proyek & Alur Eksperimen](#ringkasan-proyek--alur-eksperimen)
- [Struktur Repositori](#struktur-repositori)
- [Dataset PRDECT-ID & Protokol Split Bebas Data Leakage](#dataset-prdect-id--protokol-split-bebas-data-leakage)
- [Cara Menjalankan (Google Colab GPU T4)](#cara-menjalankan-google-colab-gpu-t4)
- [Hasil Baseline (B0 — Reproduksi Paper)](#hasil-baseline-b0--reproduksi-paper)
- [Hasil Eksperimen 1: Full Data, Loss Weighting, & Preprocessing v2](#hasil-eksperimen-1-full-data-loss-weighting--preprocessing-v2)
- [Hasil Eksperimen 2: AdamW, Cosine Scheduler, & Label Smoothing](#hasil-eksperimen-2-adamw-cosine-scheduler--label-smoothing)
- [Hasil Eksperimen 3: Mean Pooling (Jalur E2 & Rollback ke E1c)](#hasil-eksperimen-3-mean-pooling-jalur-e2--rollback-ke-e1c)
- [Sintesis Keseluruhan (B0–E3), Table V, & Table VI](#sintesis-keseluruhan-b0e3-table-v--table-vi)
- [Kesimpulan Utama](#kesimpulan-utama)
- [Referensi & Sitasi](#referensi--sitasi)

---

## Ringkasan Proyek & Alur Eksperimen

Ulasan produk di marketplace Indonesia (Tokopedia) kaya akan bahasa informal, singkatan, kata slang, tanda baca ekspresif, dan emoji. Penelitian ini memetakan ulasan produk ke dalam **5 kelas emosi dasar Shaver** (*Sadness*, *Anger*, *Love*, *Fear*, dan *Happy*) menggunakan *pretrained language model* **`indobenchmark/indobert-base-p1`** (~124,5M parameter) dengan alur *ablation study* terkontrol:

| Tahap | PIC | Notebook | Perubahan Utama | Seed | Status |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **B0 (Baseline)** | Bayu | [`B0/Reproduksi_Baseline_Paper_IndoBERT_PRDECT_ID.ipynb`](Notebooks/B0/Reproduksi_Baseline_Paper_IndoBERT_PRDECT_ID.ipynb) | Replikasi paper: TF-IDF *grid search* & IndoBERT *undersampling* (`2.796`), *preprocessing* v1, CE, `Adam(3e-6)`, 4 *epoch* | 1 (`42`) | Selesai |
| **Eksperimen 1** | Silvia | [`E1/Eksperimen1_DeepLearning.ipynb`](Notebooks/E1/Eksperimen1_DeepLearning.ipynb) | *Clean full split* bebas *leakage* (`4.621`) + *preprocessing* v2 + *Class-Weighted CE* / *Weighted Focal Loss* ($\gamma=2$) → **terpilih `E1c`** | 3 (`42, 123, 2024`) | Selesai |
| **Eksperimen 2** | Rifka | [`E2/Eksperimen2_DeepLearning.ipynb`](Notebooks/E2/Eksperimen2_DeepLearning.ipynb) | Resep `E1c` + `AdamW(lr=2e-5, wd=0.01)` + *linear warmup* 10% / *cosine decay* + *grad clip* `1.0` + *label smoothing* `0.1` + 6 & 8 *epoch* | 3 (`42, 123, 2024`) | Selesai |
| **Eksperimen 3 (via E2)** | Martino | [`E3/Eksperimen3_DeepLearning.ipynb`](Notebooks/E3/Eksperimen3_DeepLearning.ipynb) | Resep E2 (`E2_6`, `E2_8`) + ganti *CLS pooler* → **Mean Pooling** (*backbone* tetap `indobert-base-p1`) | 3 (`42, 123, 2024`) | Selesai |
| **Eksperimen 3 (Rollback)** | Tim | [`E3/Eksperimen3_Rollback_E1c_MeanPooling.ipynb`](Notebooks/E3/Eksperimen3_Rollback_E1c_MeanPooling.ipynb) | ***Rollback* ke pemenang terbaik `E1c`** + **Mean Pooling** (`Adam 3e-6`, 4 *epoch*, LS `0`) untuk mengisolasi efek *pooling* tanpa *confounding* dari E2 | 3 (`42, 123, 2024`) | Selesai |

> **Prinsip Evaluasi Anti-*Leakage*:** Seluruh eksperimen E1–E3 menggunakan *validation set* (`349`) dan *test set* (`350`) yang **identik 100%** dengan B0 (terverifikasi otomatis via *hash* MD5 `123828f4dace75fb95f34154b65ada7e`). Seleksi *best checkpoint* dan model pemenang dilakukan ketat hanya berdasarkan **Validation Macro F1**, sedangkan *Test Set* hanya dipakai untuk pelaporan akhir.

---

## Struktur Repositori

Seluruh notebook bersifat **100% *self-contained*** sehingga dapat langsung dijalankan di Google Colab (GPU T4) tanpa ketergantungan skrip eksternal.

```text
.
├── Notebooks/
│   ├── B0/
│   │   └── Reproduksi_Baseline_Paper_IndoBERT_PRDECT_ID.ipynb  # Baseline TF-IDF & IndoBERT (replikasi paper)
│   ├── E1/
│   │   └── Eksperimen1_DeepLearning.ipynb                      # E1: Full data + Weighted CE/Focal + Prep v2
│   ├── E2/
│   │   └── Eksperimen2_DeepLearning.ipynb                      # E2: AdamW + Warmup/Cosine + 6–8 ep + LS 0.1
│   └── E3/
│       ├── Eksperimen3_DeepLearning.ipynb                      # E3 (via E2): Mean Pooling pada E2_6 & E2_8
│       └── Eksperimen3_Rollback_E1c_MeanPooling.ipynb          # E3 (Rollback): Mean Pooling pada E1c
├── data/
│   ├── PRDECT-ID Dataset.csv                                   # Dataset publik PRDECT-ID (5.400 ulasan)
│   └── colloquial-indonesian-lexicon.csv                       # Kamus Alay Indonesia (auto-download fallback)
├── reports/
│   └── latex/
│       ├── main.tex                                            # Sumber LaTeX laporan paper (2 kolom A4)
│       ├── main.pdf                                            # Hasil kompilasi PDF laporan paper
│       └── figures/                                            # Seluruh gambar paper (Fig. 1 – Fig. 6)
├── results/                                                    # Ringkasan hasil TF-IDF Baseline (JSON/CSV)
├── requirements.txt                                            # Daftar library Python
└── README.md                                                   # Dokumentasi proyek
```

---

## Dataset PRDECT-ID & Protokol Split Bebas Data Leakage

Dataset **PRDECT-ID** memuat **5.400 ulasan produk** dari 29 kategori Tokopedia yang dilabeli dengan validasi ahli psikologi klinis:

| Kelas Emosi | Karakteristik Utama (Table II Paper) | Dataset Lokal (`N`) | Paper (Fig. 2) | Clean Full Train (`E1–E3`) | Bobot Kelas ($w_c$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Happy** | Pujian, kepuasan terhadap produk/penjual | 1.770 | 1.664 | 1.616 | 0.572 |
| **Sadness** | Kekecewaan dan penyesalan | 1.202 | 1.146 | 1.049 | 0.881 |
| **Fear** | Keraguan mutu/keaslian & peringatan | 920 | 886 | 771 | 1.199 |
| **Love** | Hiperbola, pujian mendalam & rekomendasi | 809 | 818 | 638 | 1.449 |
| **Anger** | Umpatan, komplain keras, huruf kapital & `!` | 699 | 687 | 547 | 1.690 |
| **Total** | **29 kategori produk Tokopedia** | **5.400** | **5.201** | **4.621** | — |

### Ringkasan Pembagian Data & Pembersihan Kebocoran

- **B0 (*Baseline*):** *Random undersampling* mengikuti kelas minoritas (`Anger = 699` → `3.495` data) lalu *stratified split* 80/10/10 (`seed = 42`): **Train = 2.796**, **Val = 349**, **Test = 350** (tepat 70/kelas).
- **E1–E3 (*Clean Split*):** Mempertahankan **Val = 349** dan **Test = 350** identik dengan B0. Dari `4.701` data latih penuh mentah, dilakukan *data leakage removal* dua lapis: membuang **65 duplikat identik** (pada `clean_v1` atau `clean_v2`) dan **15 *near-duplicate*** (*cosine similarity* TF-IDF karakter 3–5 *gram* $\ge 0.90$ untuk ulasan $\ge 4$ kata) terhadap *validation*/*test set*. Total **80 sampel bocor** dibuang sehingga tersisa:
  - **Full Train (bersih):** `4.621` ulasan
  - **Undersample Train kontrol `E0` (bersih):** `2.740` ulasan
  - **Validation / Test (terkunci):** `349` / `350` ulasan
  - **MD5 `split_signature`:** `123828f4dace75fb95f34154b65ada7e` (terverifikasi identik di E1, E2, E3, dan E3 Rollback).

---

## Cara Menjalankan (Google Colab GPU T4)

1. Buka notebook yang diinginkan dari folder `Notebooks/` di **Google Colab**.
2. Aktifkan GPU melalui **Runtime → Change runtime type → T4 GPU**.
3. Pastikan file `data/PRDECT-ID Dataset.csv` tersedia di Google Drive (`/content/drive/MyDrive/PRDECT-ID Dataset.csv`) atau unggah saat diminta oleh sel *load dataset*.
4. Jalankan **Runtime → Run all**. Setiap notebook E1–E3 otomatis menyimpan progres per *run* ke `results.json` di Google Drive sehingga aman dilanjutkan bila sesi Colab terputus.

---

## Hasil Baseline (B0 — Reproduksi Paper)

Dijalankan pada Google Colab GPU Tesla T4 (`seed = 42`, durasi *fine-tuning* IndoBERT `159.7` detik) menggunakan *preprocessing* v1 (4.330 entri Kamus Alay terfilter + *blocklist*/*overrides* e-commerce).

### 1. Baseline TF-IDF (Replikasi Table III)

| Classifier | Best Config (`ngram_range`, `max_features`) | Validation Macro F1 | Test Macro F1 | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **LinearSVC** *(Terbaik)* | `1:5`, `50.000` | **0.6410** | **0.6058** | **0.6057** |
| LogisticRegression | `1:5`, `50.000` | 0.6287 | 0.6008 | 0.5971 |
| MultinomialNB | `1:5`, `50.000` | 0.6284 | 0.6020 | 0.6000 |
| *Paper [1] (Ref.)* | `1:5`, `100.000` | *0.6200* | — | — |

### 2. Baseline IndoBERT-base-p1 (`Adam`, `lr=3e-6`, `bs=32`, 4 *epoch*)

| Epoch | Paper Train F1 (Table V) | B0 Train Loss | B0 Train Macro F1 | B0 Val Loss | B0 Val Macro F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.38 | 1.3567 | 0.4202 | 1.0653 | 0.5727 |
| 2 | 0.56 | 0.9748 | 0.5709 | 0.8978 | 0.6287 |
| 3 | 0.64 | 0.8376 | 0.6523 | 0.8189 | 0.6528 |
| **4** *(Best)* | **0.67** | **0.7513** | **0.6794** | **0.7737** | **0.6590** |

- **B0 Test Macro F1:** **`0.6517`** (unggul **`+0.0459`** atas TF-IDF *LinearSVC*).
- **F1 per kelas B0 (*Test Set*, `N=350`):** `Love = 0.82`, `Happy = 0.76`, `Sadness = 0.60`, `Anger = 0.60`, `Fear = 0.48`.

---

## Hasil Eksperimen 1: Full Data, Loss Weighting, & Preprocessing v2

Eksperimen 1 mempertahankan *hyperparameter training* B0 (`Adam 3e-6`, `bs=32`, 4 *epoch*) dan menguji tiga perbaikan *data-centric* secara bertahap pada 3 *random seed* (`42, 123, 2024`):
1. **Full Training Data (`4.621`)** tanpa *undersampling*.
2. **Loss Weighting:** *Class-Weighted CE* dan *Class-Weighted Focal Loss* ($\gamma = 2.0$).
3. **Preprocessing v2:** mempertahankan tanda `!`, `!!`, `?`, menambah token `"kapital"` untuk ulasan dengan $\ge 2$ kata huruf besar penuh ($\ge 3$ huruf), serta konversi emoji ke kata bahasa Indonesia via `emoji.demojize`.

### 1. Hasil Ablation Study Eksperimen 1 (Rata-Rata 3 Seed)

| Kode | Data Latih | Prep | Loss Function | Val Macro F1 (±std) | Test Macro F1 (±std) | Test Acc | Δ Test F1 vs E0 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `E0` *(Kontrol)* | Undersample (`2.740`) | v1 | CE biasa | 0.6655 ± 0.0107 | 0.6339 ± 0.0145 | 0.6352 | 0.0000 |
| `E1ce` | Full (`4.621`) | v1 | CE biasa | 0.6577 ± 0.0194 | 0.6399 ± 0.0247 | 0.6438 | +0.0059 |
| `E1a` | Full (`4.621`) | v1 | Weighted CE | 0.6768 ± 0.0195 | 0.6608 ± 0.0111 | 0.6619 | +0.0269 |
| `E1b` | Full (`4.621`) | v2 | Weighted CE | 0.6767 ± 0.0072 | **0.6912 ± 0.0182** | **0.6914** | +0.0572 |
| **`E1c`** *(Terpilih)* | Full (`4.621`) | v2 | **Weighted Focal ($\gamma=2$)** | **0.6907 ± 0.0112** | 0.6843 ± 0.0134 | 0.6838 | **+0.0503** |

### 2. Paired Ablation per Seed & F1 per Kelas (Eksperimen 1)

| Perbandingan | Faktor yang Diisolasi | Δ Val F1 | Δ Test F1 (±std) | Naik di |
| :--- | :--- | :---: | :---: | :---: |
| `E0 → E1ce` | Full data tanpa bobot kelas | −0.0078 | +0.0059 ± 0.0391 | 2/3 seed |
| `E1ce → E1a` | Penambahan *Class-Weighted CE* | +0.0191 | +0.0210 ± 0.0226 | 2/3 seed |
| `E1a → E1b` | **Perbaikan *Preprocessing* v2 (v1 → v2)** | −0.0001 | **+0.0303 ± 0.0180** | **3/3 seed** |
| `E1b → E1c` | *Weighted Focal* vs *Weighted CE* (prep v2) | +0.0139 | −0.0069 ± 0.0050 | 0/3 seed |
| **`E0 → E1c`** | **Total konfigurasi terpilih vs kontrol E0** | **+0.0252** | **+0.0503 ± 0.0279** | **3/3 seed** |

| Kode | Sadness | Anger | Love | Fear | Happy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `E0` | 0.559 | 0.575 | 0.788 | 0.515 | 0.732 |
| `E1ce` | 0.592 | 0.555 | 0.754 | 0.492 | **0.806** |
| `E1a` | **0.599** | 0.600 | 0.825 | 0.500 | 0.780 |
| `E1b` | 0.597 | **0.668** | **0.829** | **0.571** | 0.790 |
| **`E1c`** *(Terpilih)* | **0.599** | 0.651 | 0.826 | 0.567 | 0.778 |

> **Insight E1:** *Preprocessing* v2 menyumbang lonjakan terbesar (`+0.0303` di 3/3 *seed*), mengangkat F1 `Anger` (`0.600 → 0.668`) dan `Fear` (`0.500 → 0.571`). Berdasarkan aturan seleksi *Validation Macro F1*, **`E1c`** (`0.6907`) terpilih sebagai pemenang E1 (sekaligus memiliki *std* uji lebih stabil dari `E1b`).

---

## Hasil Eksperimen 2: AdamW, Cosine Scheduler, & Label Smoothing

Berangkat dari kontrol **`E1c`** (reproduksi eksak hingga 4 desimal), Eksperimen 2 hanya mengubah *training recipe*: `AdamW(lr=2e-5, weight_decay=0.01)` tanpa *weight decay* pada `bias` dan `LayerNorm.weight`, *linear warmup* 10% + *cosine decay*, *gradient clipping* `1.0`, durasi 6–8 *epoch*, serta *label smoothing* `0.1` pada *Weighted Focal Loss*.

### 1. Ringkasan Hasil Eksperimen 2 (Rata-Rata 3 Seed)

| Kode | Optimizer & Scheduler | Epoch | LS | Best Ep | Val Macro F1 (±std) | Test Macro F1 (±std) | Test Acc | Δ Test F1 vs E1c |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1c`** *(Kontrol)* | `Adam(3e-6)`, tanpa scheduler | 4 | 0.0 | 3.67 | **0.6907 ± 0.0112** | **0.6843 ± 0.0134** | **0.6838** | 0.0000 |
| `E2a` | `AdamW(2e-5)`, warmup + cosine | 8 | 0.0 | 3.33 | 0.6799 ± 0.0048 | 0.6745 ± 0.0114 | 0.6733 | −0.0098 |
| `E2_6` | `AdamW(2e-5)`, warmup + cosine | 6 | 0.1 | 2.33 | 0.6832 ± 0.0037 | 0.6743 ± 0.0138 | 0.6743 | −0.0100 |
| `E2_8` *(Terpilih internal E2)* | `AdamW(2e-5)`, warmup + cosine | 8 | 0.1 | 3.00 | 0.6888 ± 0.0087 | 0.6676 ± 0.0093 | 0.6676 | −0.0167 |

### 2. Paired Ablation & F1 per Kelas (Eksperimen 2)

| Perbandingan | Perubahan | Δ Val F1 | Δ Test F1 (±std) | Naik di |
| :--- | :--- | :---: | :---: | :---: |
| `E1c → E2a` | `AdamW(2e-5)` + warmup/cosine, 8 ep, LS `0` | −0.0107 | −0.0098 ± 0.0189 | 1/3 seed |
| `E2a → E2_8` | Penambahan *label smoothing* `0.1` (8 ep) | +0.0088 | −0.0069 ± 0.0071 | 0/3 seed |
| `E2_6 → E2_8` | Penambahan *epoch* 6 → 8 (LS `0.1`) | +0.0056 | −0.0067 ± 0.0058 | 0/3 seed |
| `E1c → E2_8` | Total kandidat terpilih E2 vs kontrol `E1c` | −0.0019 | −0.0167 ± 0.0213 | 1/3 seed |

| Kode | Sadness | Anger | Love | Fear | Happy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`E1c`** *(Kontrol)* | **0.599** | **0.651** | **0.826** | 0.567 | 0.778 |
| `E2a` | 0.582 | 0.630 | 0.810 | **0.572** | 0.778 |
| `E2_6` | 0.596 | 0.597 | 0.808 | **0.572** | **0.798** |
| `E2_8` | 0.578 | 0.576 | 0.816 | **0.572** | 0.796 |

> **Insight E2:** Seluruh varian E2 belum melampaui kontrol `E1c`. Laju belajar `2e-5` pada `4.621` ulasan memicu *early overfitting* (*best epoch* berhenti di 2,33–3,00 lalu *validation loss* naik hingga `0.90–0.96` di *epoch* 5–8), dan *label smoothing* `0.1` menurunkan F1 kelas `Anger` dari `0.651` menjadi `0.576`.

---

## Hasil Eksperimen 3: Mean Pooling (Jalur E2 & Rollback ke E1c)

Eksperimen 3 mempertahankan *backbone* identik (`indobenchmark/indobert-base-p1`) dan hanya mengganti *CLS pooler* bawaan menjadi **`MeanPooledClassifier`** (*masked mean pooling* atas `last_hidden_state` → `Dropout(0.1)` → `Linear(768, 5)`). Pengujian dilakukan melalui **dua jalur**:
1. **Jalur E2:** berpasangan di atas resep E2 (`E2_6 vs E3_6` dan `E2_8 vs E3_8`).
2. **Jalur *Rollback* (`E3_E1c`):** kembali ke resep pemenang terbaik `E1c` (`Adam 3e-6`, 4 *epoch*, LS `0`) guna membuktikan efek *Mean Pooling* tanpa *confounding effect* dari *overfitting* E2.

### 1. Hasil Lengkap & Paired Ablation Eksperimen 3 (Rata-Rata 3 Seed)

| Kode | Jalur / Resep Dasar | Pooling | Best Ep | Val Macro F1 (±std) | Test Macro F1 (±std) | Test Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `E2_6` *(Kontrol)* | E2 (`AdamW 2e-5`, 6 ep, LS `0.1`) | CLS pooler | 2.33 | 0.6832 ± 0.0037 | 0.6743 ± 0.0138 | 0.6743 |
| `E3_6` *(Terpilih E3-E2)* | E2 (`AdamW 2e-5`, 6 ep, LS `0.1`) | **Mean pooling** | 2.33 | 0.6621 ± 0.0157 | 0.6648 ± 0.0254 | 0.6648 |
| `E2_8` *(Kontrol)* | E2 (`AdamW 2e-5`, 8 ep, LS `0.1`) | CLS pooler | 3.00 | 0.6888 ± 0.0087 | 0.6676 ± 0.0093 | 0.6676 |
| `E3_8` | E2 (`AdamW 2e-5`, 8 ep, LS `0.1`) | **Mean pooling** | 3.33 | 0.6594 ± 0.0188 | 0.6749 ± 0.0038 | 0.6752 |
| **`E1c`** *(Kontrol Rollback)* | E1 (`Adam 3e-6`, 4 ep, LS `0.0`) | CLS pooler | 3.67 | **0.6907 ± 0.0112** | **0.6843 ± 0.0134** | **0.6838** |
| **`E3_E1c`** *(Rollback)* | E1 (`Adam 3e-6`, 4 ep, LS `0.0`) | **Mean pooling** | 4.00 | 0.6558 ± 0.0147 | 0.6554 ± 0.0090 | 0.6562 |

| Pasangan Ablasi | Resep Dasar | Δ Val F1 | Δ Test F1 (±std) | Naik di |
| :--- | :--- | :---: | :---: | :---: |
| `E2_6 → E3_6` | E2 (`AdamW 2e-5`, 6 ep, LS `0.1`) | −0.0211 | −0.0095 ± 0.0376 | 1/3 seed |
| `E2_8 → E3_8` | E2 (`AdamW 2e-5`, 8 ep, LS `0.1`) | −0.0294 | +0.0073 ± 0.0127 | 2/3 seed |
| **`E1c → E3_E1c`** | **Rollback (`Adam 3e-6`, 4 ep, LS `0.0`)** | **−0.0348** | **−0.0289 ± 0.0176** | **0/3 seed** |

### 2. Perbandingan Per Kelas: CLS Pooler (`E1c`) vs Mean Pooling (`E3_E1c`)

| Kelas | `E1c` Precision | `E1c` Recall | `E1c` F1 | `E3_E1c` Precision | `E3_E1c` Recall | `E3_E1c` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sadness | 0.616 | 0.586 | **0.599** | 0.556 | 0.619 | 0.576 |
| **Anger** | 0.717 | **0.600** | **0.651** | 0.779 | **0.462** | **0.577** |
| Love | 0.783 | 0.876 | **0.826** | 0.800 | 0.795 | 0.796 |
| Fear | 0.517 | 0.633 | **0.567** | 0.499 | 0.629 | 0.550 |
| Happy | 0.843 | 0.724 | **0.778** | 0.782 | 0.776 | **0.778** |
| **Macro Avg** | **0.695** | **0.684** | **0.684** | 0.683 | 0.656 | 0.655 |

> **Insight E3 & Rollback:** *Mean Pooling* menurunkan *Validation Macro F1* pada **ketiga skenario**, termasuk turun di **0/3 *seed*** saat *rollback* ke `E1c`. *Uniform mean pooling* meredam sinyal emosi lokal pada segelintir token kunci (kata kasar, `!!`, token `"kapital"`), sehingga *Recall* kelas `Anger` anjlok dari `0.600` ke `0.462` dan banyak ulasan `Anger`/`Fear` salah terklasifikasi sebagai `Sadness`.

---

## Sintesis Keseluruhan (B0–E3), Table V, & Table VI

### 1. Tabel Sintesis Keseluruhan (Seluruh 13 Konfigurasi)

| Tahap | Kode | Ringkasan Konfigurasi | Seed | Val Macro F1 | Test Macro F1 (±std) | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| B0 | `TF-IDF (LinearSVC)` | `1:5, 50k`, undersample mentah | 1 | 0.6410 | 0.6058 | Baseline tradisional |
| B0 | `IndoBERT B0` | Undersample (`2.796`), v1, CE, `Adam 3e-6`, 4 ep | 1 | 0.6590 | 0.6517 | Baseline replikasi paper |
| E1 | `E0` | Kontrol B0 bebas *leakage* (`2.740`), v1, CE | 3 | 0.6655 | 0.6339 ± 0.0145 | Kontrol E1 |
| E1 | `E1ce` | Full (`4.621`), v1, CE biasa | 3 | 0.6577 | 0.6399 ± 0.0247 | Data penuh saja |
| E1 | `E1a` | Full (`4.621`), v1, Weighted CE | 3 | 0.6768 | 0.6608 ± 0.0111 | + bobot kelas |
| E1 | `E1b` | Full (`4.621`), v2, Weighted CE | 3 | 0.6767 | **0.6912 ± 0.0182** | *Test F1 tertinggi (Val < E1c)* |
| **E1** | **`E1c`** | **Full (`4.621`), v2, Weighted Focal ($\gamma=2$), `Adam 3e-6`, 4 ep** | **3** | **0.6907** | **0.6843 ± 0.0134** | **Model Akhir Terpilih** |
| E2 | `E2a` | `E1c` + `AdamW 2e-5`, warmup/cosine, 8 ep, LS `0` | 3 | 0.6799 | 0.6745 ± 0.0114 | Ditolak (kalah vs `E1c`) |
| E2 | `E2_6` | `E1c` + `AdamW 2e-5`, warmup/cosine, 6 ep, LS `0.1` | 3 | 0.6832 | 0.6743 ± 0.0138 | Ditolak (kalah vs `E1c`) |
| E2 | `E2_8` | `E1c` + `AdamW 2e-5`, warmup/cosine, 8 ep, LS `0.1` | 3 | 0.6888 | 0.6676 ± 0.0093 | Terpilih internal E2 (kalah vs `E1c`) |
| E3 (via E2) | `E3_6` | `E2_6` + Mean Pooling (6 ep, LS `0.1`) | 3 | 0.6621 | 0.6648 ± 0.0254 | Ditolak (turun vs `E2_6`) |
| E3 (via E2) | `E3_8` | `E2_8` + Mean Pooling (8 ep, LS `0.1`) | 3 | 0.6594 | 0.6749 ± 0.0038 | Ditolak (Val turun vs `E2_8`) |
| E3 (Rollback) | `E3_E1c` | `E1c` + Mean Pooling (`Adam 3e-6`, 4 ep, LS `0`) | 3 | 0.6558 | 0.6554 ± 0.0090 | Ditolak (turun di 3/3 seed) |

### 2. Perbandingan Progres F1-Score per Epoch (Format Table V Paper)

| Model (Metrik) | Ep 1 | Ep 2 | Ep 3 | Ep 4 | Ep 5 | Ep 6 | Ep 7 | Ep 8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Paper [1] *(Train F1)* | 0.38 | 0.56 | 0.64 | 0.67 | — | — | — | — |
| B0 *(Train F1, 1 seed)* | 0.42 | 0.57 | 0.65 | 0.68 | — | — | — | — |
| B0 *(Val F1, 1 seed)* | 0.57 | 0.63 | 0.65 | 0.66 | — | — | — | — |
| **`E1c` *(Val F1, 3 seed)*** | **0.61** | **0.65** | **0.68** | **0.68** | — | — | — | — |
| `E2_8` *(Val F1, 3 seed)* | 0.63 | 0.67 | 0.66 | 0.68 | 0.67 | 0.65 | 0.64 | 0.65 |
| `E3_6` *(Val F1, 3 seed)* | 0.61 | 0.65 | 0.66 | 0.64 | 0.64 | 0.63 | — | — |
| `E3_E1c` *(Val F1, 3 seed)* | 0.59 | 0.62 | 0.65 | 0.66 | — | — | — | — |

*(Catatan: angka 3 seed pada tabel di atas adalah rata-rata Val F1 pada epoch yang sama; rata-rata best checkpoint `E1c` adalah `0.6907` karena seed 42 mencapai puncak di epoch 3).*

### 3. Metrik per Kelas: Paper [1] vs Model Terbaik `E1c` (Format Table VI Paper, `N=350`)

| Kelas Emosi | Paper P | Paper R | Paper F1 | `E1c` P | `E1c` R | **`E1c` F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sadness | 0.58 | 0.78 | 0.66 | 0.616 | 0.586 | **0.599** |
| **Anger** | 0.65 | 0.61 | 0.63 | **0.717** | 0.600 | **0.651** *(> paper)* |
| Love | 0.84 | 0.83 | 0.83 | 0.783 | **0.876** | **0.826** |
| Fear | 0.63 | 0.58 | 0.60 | 0.517 | **0.633** | **0.567** |
| Happy | 0.81 | 0.81 | 0.81 | **0.843** | 0.724 | **0.778** |
| **Macro Avg** | **0.70** | **0.72** | **0.71** | **0.695** | **0.684** | **0.684** *(68.43%)* |

---

## Kesimpulan Utama

1. **`E1c` adalah model terbaik keseluruhan** dengan *Validation Macro F1* **`69.07%`** dan *Test Macro F1* **`68.43% ± 1.34%`** (`+5.03%` di atas kontrol bebas *leakage* `E0` di 3/3 *seed*, `+3.26%` di atas B0, bahkan melampaui *confusion matrix* Fig. 5 paper `67.97%` dan skor kelas `Anger` paper `0.651 vs 0.63`).
2. **Perbaikan *data-centric* paling dominan:** pada dataset ulasan berbahasa Indonesia berukuran menengah (~4.600 sampel latih), retensi data penuh, pembersihan *data leakage*, *loss weighting*, dan *preprocessing* v2 memberi kenaikan jauh lebih besar daripada perubahan *optimizer* agresif (`E2`) maupun penggantian *pooling* (`E3`).
3. **Hasil negatif E2 dan E3 terverifikasi secara bersih:** *AdamW* `2e-5` dengan 6–8 *epoch* memicu *early overfitting*, sedangkan *Mean Pooling* konsisten menurunkan *Validation Macro F1* baik di jalur E2 maupun saat *rollback* ke `E1c` akibat teredamnya sinyal kata kunci emosi kelas `Anger`.

---

## Referensi & Sitasi

1. **Paper Utama:** Richard, J. R. Andres, J. P. Soetandar, R. Sutoyo, & H. Riza (2023). *Emotion Recognition Model using Product Review from Indonesia Marketplace.* Proc. IEEE COSITE 2023, pp. 67–71. DOI: `10.1109/COSITE60233.2023.10249811`.
2. **Dataset PRDECT-ID:** R. Sutoyo et al. (2022). *PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks.* Data in Brief, vol. 44, 108554.
3. **IndoBERT:** B. Wilie et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL-IJCNLP 2020 (`indobenchmark/indobert-base-p1`).
4. **Kamus Alay:** N. A. Salsabila et al. (2018). *Colloquial Indonesian Lexicon.* IALP 2018 (`nasalsabila/kamus-alay`).
5. **Focal Loss:** T.-Y. Lin et al. (2017). *Focal Loss for Dense Object Detection.* IEEE ICCV 2017.
6. **AdamW:** I. Loshchilov & F. Hutter (2019). *Decoupled Weight Decay Regularization.* ICLR 2019.
7. **Label Smoothing:** R. Müller, S. Kornblith, & G. E. Hinton (2019). *When Does Label Smoothing Help?* NeurIPS 2019.
8. **Mean Pooling (Sentence-BERT):** N. Reimers & I. Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP-IJCNLP 2019.
