# Replikasi Paper: Emotion Recognition Model using Product Review from Indonesia Marketplace

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-IndoBERT--base--p1-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/indobenchmark/indobert-base-p1)
[![IEEE COSITE 2023](https://img.shields.io/badge/Paper-IEEE%20COSITE%202023-00629B)](https://doi.org/10.1109/COSITE60233.2023.10249811)

Repositori **Tugas Besar Deep Learning** yang mereplikasi eksperimen klasifikasi 5 emosi Shaver pada ulasan produk marketplace Indonesia (**PRDECT-ID**) menggunakan baseline **TF-IDF** dan fine-tuning **IndoBERT-base-p1**, berdasarkan paper:

> **Richard, Jomari Rasheed Andres, Jason Pratama Soetandar, Rhio Sutoyo, & Hammam Riza (2023).**  
> *Emotion Recognition Model using Product Review from Indonesia Marketplace.*  
> 2023 2nd International Conference on Computer System, Information Technology, and Electrical Engineering (COSITE), IEEE.  
> DOI: [`10.1109/COSITE60233.2023.10249811`](https://doi.org/10.1109/COSITE60233.2023.10249811)

---

## Daftar Isi

- [Ringkasan Proyek](#ringkasan-proyek)
- [Dataset PRDECT-ID](#dataset-prdect-id)
- [Struktur Repositori](#struktur-repositori)
- [Metodologi & Pipeline](#metodologi--pipeline)
- [Instalasi & Cara Menjalankan](#instalasi--cara-menjalankan)
  - [Opsi 1: Google Colab (Disarankan — GPU T4)](#opsi-1-google-colab-disarankan--gpu-t4)
  - [Opsi 2: Menjalankan Lokal via Script Python](#opsi-2-menjalankan-lokal-via-script-python)
- [Konfigurasi Hyperparameter](#konfigurasi-hyperparameter)
- [Hasil Eksperimen: BASELINE (REPRODUKSI PAPER)](#hasil-eksperimen-baseline-reproduksi-paper)
- [Referensi & Sitasi](#referensi--sitasi)

---

## Ringkasan Proyek

Ulasan produk di marketplace Indonesia (seperti Tokopedia) kaya akan bahasa informal, singkatan, dan kata slang. Penelitian ini bertujuan mengklasifikasikan ulasan produk ke dalam **5 kelas emosi dasar Shaver** (*Love*, *Happy*, *Sadness*, *Anger*, dan *Fear*) dengan membandingkan:

1. **Baseline Model**: Ekstraksi fitur **TF-IDF** dengan grid search `max_features` × `ngram_range` menggunakan classifier `MultinomialNB`, `LogisticRegression`, dan `LinearSVC` (replikasi **Table III**).
2. **Model Utama**: Fine-tuning pre-trained Indonesian language model **`indobenchmark/indobert-base-p1`** dengan optimizer `Adam`, `lr = 3e-6`, `batch_size = 32`, selama `4 epoch` (replikasi **Table IV, V, VI** serta **Fig. 3 & Fig. 5**).

Seluruh seleksi model dan checkpoint terbaik dilakukan berdasarkan **Validation Macro F1-Score** untuk menghindari *data leakage* pada *test set*.

---

## Dataset PRDECT-ID

Dataset yang digunakan adalah **PRDECT-ID** (*Product Reviews Dataset for Emotions Classification Tasks - Indonesian*), berisi ulasan produk dari **29 kategori produk Tokopedia** yang dilabeli oleh ahli psikologi klinis.

| Kelas Emosi | Deskripsi Singkat (Table II) | Dataset Lokal (`PRDECT-ID Dataset.csv`) | Paper (Fig. 2) |
| :--- | :--- | :---: | :---: |
| **Happy** (*Happiness*) | Pujian, kepuasan terhadap produk/penjual, sesuai deskripsi | 1.770 | 1.664 |
| **Sadness** | Kekecewaan atau penyesalan terhadap produk/penjual | 1.202 | 1.146 |
| **Fear** | Keraguan kualitas/keaslian & peringatan untuk pembeli lain | 920 | 886 |
| **Love** | Ekspresi suka/hiperbola, pujian mendalam & rekomendasi | 809 | 818 |
| **Anger** | Kata kasar/umpatan, komplain keras, huruf kapital & tanda seru | 699 | 687 |
| **Total** | **29 kategori produk Tokopedia (11 kolom)** | **5.400** | **5.201** |

### Balancing & Pembagian Data (Section III.E)

Karena distribusi kelas tidak seimbang (*imbalanced*), seluruh kelas di-**undersampling** mengikuti kelas minoritas (`Anger` = **699** ulasan per kelas → **3.495** data seimbang), lalu dibagi secara *stratified* (**80% / 10% / 10%**):

| Split | Jumlah Data | Distribusi per Kelas |
| :--- | :---: | :--- |
| **Train (80%)** | 2.796 | ~559 ulasan / kelas |
| **Validation (10%)** | 349 | ~70 ulasan / kelas |
| **Test (10%)** | 350 | 70 ulasan / kelas |

---

## Struktur Repositori

```text
.
├── Replikasi_Paper_IndoBERT_PRDECT_ID.ipynb      # Notebook utama end-to-end (selaras dengan src/, siap Colab T4)
├── Notebooks/
│   └── Replikasi_Paper_IndoBERT_PRDECT_ID_OUTPUT.ipynb  # Output eksekusi Colab T4 — BASELINE (REPRODUKSI PAPER)
├── PRDECT-ID Dataset.csv                         # Dataset ulasan produk PRDECT-ID (5.400 baris)
├── requirements.txt                              # Daftar library Python yang dibutuhkan
├── .gitignore                                    # Daftar file/folder yang tidak di-push ke GitHub
├── README.md                                     # Dokumentasi proyek
├── src/
│   ├── preprocessing.py                          # Pembersihan teks, Kamus Alay terfilter, undersampling & split
│   ├── train_tfidf.py                            # Grid search baseline TF-IDF (replikasi Table III)
│   ├── train_indobert.py                         # Fine-tuning IndoBERT-base-p1 (replikasi Table IV & V)
│   └── visualize_and_report.py                   # Pembuatan grafik (Fig. 2, 3, 5) & laporan perbandingan paper
├── data/                                         # Kamus Alay (otomatis diunduh saat dijalankan, di-ignore git)
├── results/                                      # Output metrik JSON/CSV & gambar grafik evaluasi
├── models/                                       # Checkpoint bobot model (opsional, di-ignore git)
└── Presentasi_Replikasi_IndoBERT_PRDECT_ID.pptx  # Slide presentasi ringkasan paper & alur replikasi
```

> **Catatan:** File `data/colloquial-indonesian-lexicon.csv` (Kamus Alay dari [`nasalsabila/kamus-alay`](https://github.com/nasalsabila/kamus-alay)) akan **diunduh otomatis** oleh notebook maupun `src/preprocessing.py` jika belum tersedia secara lokal.

---

## Metodologi & Pipeline

Alur replikasi terdiri dari **7 tahap utama**:

1. **Setup & Konfigurasi**: Penetapan hyperparameter (`seed = 42`, `cudnn.deterministic = True`) dan deteksi perangkat (`CUDA` / `CPU`).
2. **Load Dataset & Distribusi Kelas (Fig. 2)**: Memuat `PRDECT-ID Dataset.csv` dan membandingkan distribusi kelas lokal vs paper.
3. **Pre-Processing Teks (Sec. III.C)**:
   - Case folding (*lowercase*), penghapusan URL dan karakter non-ASCII/emoji.
   - Ekspansi reduplikasi angka bahasa Indonesia (mis. `hati2` → `hati hati`).
   - Penghapusan angka, tanda baca, dan simbol non-alfabet.
   - Tokenisasi dan normalisasi slang menggunakan **Kamus Alay terfilter** + *blocklist* istilah e-commerce (`original`, `packing`, `seller`, `ongkir`, `retur`, dll.) + *override* khusus e-commerce + penanganan pemanjangan huruf (*elongation*).
4. **Undersampling & Stratified Split (Sec. III.E)**: Penyeimbangan kelas ke 699 ulasan/kelas dan pembagian *stratified* 80/10/10.
5. **Baseline TF-IDF (Table III)**: Grid search `max_features ∈ {50000, 100000, 150000}` × `ngram_range ∈ (1,1)..(1,5)` pada `MultinomialNB`, `LogisticRegression`, dan `LinearSVC`. Konfigurasi terbaik dipilih berdasarkan **Validation Macro F1**.
6. **Fine-Tuning IndoBERT-base-p1 (Table IV & V)**: Training 4 epoch dengan *dynamic padding* (`max_length = 256`), optimizer `Adam` (`lr = 3e-6`), dan penyimpanan *state* terbaik berdasarkan Validation Macro F1.
7. **Evaluasi & Visualisasi (Fig. 3, Table VI, Fig. 5)**: Perbandingan kurva akurasi & F1 per epoch, metrik Precision/Recall/F1 per kelas pada *test set*, *confusion matrix*, serta ringkasan selisih IndoBERT vs TF-IDF.

---

## Instalasi & Cara Menjalankan

### Opsi 1: Google Colab (Disarankan — GPU T4)

1. Buka file [`Replikasi_Paper_IndoBERT_PRDECT_ID.ipynb`](Replikasi_Paper_IndoBERT_PRDECT_ID.ipynb) di **Google Colab**.
2. Aktifkan akselerasi GPU melalui menu **Runtime → Change runtime type → T4 GPU**.
3. Pastikan file `PRDECT-ID Dataset.csv` tersedia (upload langsung saat diminta oleh sel kode #2 atau simpan di Google Drive `/content/drive/MyDrive/PRDECT-ID Dataset.csv`).
4. Klik **Runtime → Run all**.

### Opsi 2: Menjalankan Lokal via Script Python

#### 1. Clone Repositori & Buat Virtual Environment

```bash
git clone <url-repositori-anda>
cd "<nama-folder-repositori>"
python -m venv .venv
```

Aktifkan virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

#### 2. Install Dependensi

```bash
pip install -r requirements.txt
```

> Untuk percepatan GPU lokal (NVIDIA CUDA), pastikan memasang build PyTorch yang sesuai dengan versi CUDA perangkat Anda dari [pytorch.org](https://pytorch.org/get-started/locally/).

#### 3. Jalankan Tahapan Pipeline

```bash
# 1. Uji preprocessing, auto-download Kamus Alay, dan split 80/10/10
python src/preprocessing.py

# 2. Jalankan baseline TF-IDF (Grid Search Table III)
python src/train_tfidf.py

# 3. Jalankan fine-tuning IndoBERT-base-p1 (Table IV & V)
python src/train_indobert.py

# 4. Generate grafik (Fig. 2, Fig. 3, Fig. 5) dan laporan perbandingan Table VI
python src/visualize_and_report.py
```

#### Argumen CLI Opsional (`src/train_indobert.py`)

```bash
python src/train_indobert.py \
  --model-name indobenchmark/indobert-base-p1 \
  --lr 3e-6 \
  --batch-size 32 \
  --epochs 4 \
  --max-length 256 \
  --seed 42 \
  --save-model
```

Output hasil eksperimen disimpan di folder `results/`:
- `results/tfidf_results.json`, `results/tfidf_table3_val.csv`, `results/tfidf_table3_test.csv`
- `results/indobert_replication.json`
- `results/fig2_data_distribution.png`, `results/fig3_training_validation.png`, `results/fig5_confusion_matrix.png`

---

## Konfigurasi Hyperparameter

| Parameter | Nilai | Keterangan |
| :--- | :--- | :--- |
| Pre-trained Model | `indobenchmark/indobert-base-p1` | 12 Transformer layers, 768 hidden dim (~124M params) |
| Optimizer | `Adam` | Mengikuti skenario fine-tuning IndoNLU pada paper |
| Learning Rate | `3e-6` | Konfigurasi terbaik pada **Table IV** paper |
| Batch Size | `32` | Konfigurasi terbaik pada **Table IV** paper |
| Epochs | `4` | Sesuai **Table V** & **Fig. 3** paper |
| Max Sequence Length | `256` | Mencakup seluruh panjang ulasan tanpa pemotongan berarti |
| Random Seed | `42` | Reprodusibilitas penuh (Python, NumPy, PyTorch, cuDNN) |
| Rasio Split | `80% / 10% / 10%` | Stratified Train / Validation / Test setelah undersampling |

---

## Hasil Eksperimen: BASELINE (REPRODUKSI PAPER)

> **Status Eksperimen: `BASELINE (REPRODUKSI PAPER)`**  
> Seluruh angka di bawah ini merupakan hasil eksekusi aktual dari replikasi persis konfigurasi paper (**Richard et al., 2023**) pada notebook [`Notebooks/Replikasi_Paper_IndoBERT_PRDECT_ID_OUTPUT.ipynb`](Notebooks/Replikasi_Paper_IndoBERT_PRDECT_ID_OUTPUT.ipynb) menggunakan **Google Colab GPU Tesla T4** (`seed = 42`, durasi fine-tuning IndoBERT `159,7 detik`). Hasil ini dijadikan acuan **BASELINE (REPRODUKSI PAPER)** sebelum eksperimen lanjutan untuk peningkatan performa.

### 1. Perbandingan Keseluruhan (Macro F1-Score)

| Model | Target Paper | Hasil BASELINE — Reproduksi Paper (`seed=42`, Tesla T4) |
| :--- | :---: | :---: |
| **Baseline TF-IDF** (`LinearSVC`, `1:5`, `mf=50.000` — Table III) | `62.00%` | `64.10%` (Val) / `60.58%` (Test) |
| **IndoBERT-base-p1** (`lr=3e-6, bs=32, ep=4` — Table IV/VI & Fig. 5) | `71.00%` (Val/Table VI) / `67.97%` (Fig. 5) | **`65.90%` (Val) / `65.17%` (Test)** |
| **Selisih (IndoBERT − TF-IDF)** | `+9.00%` | **`+1.80%` (Val) / `+4.59%` (Test)** |

### 2. Ringkasan Baseline TF-IDF (Replikasi Table III)

| Classifier | Best Config (`ngram_range`, `max_features`) | Validation Macro F1 | Test Macro F1 | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **LinearSVC** *(Terbaik)* | `1:5`, `50.000` | **0.6410** | **0.6058** | 0.6057 |
| **LogisticRegression** | `1:5`, `50.000` | 0.6287 | 0.6008 | 0.5971 |
| **MultinomialNB** | `1:5`, `50.000` | 0.6284 | 0.6020 | 0.6000 |

### 3. Progres Training IndoBERT-base-p1 per Epoch (Replikasi Table V & Fig. 3)

| Epoch | Paper Train F1 (Table V) | Replikasi Train Loss | Replikasi Train Macro F1 | Replikasi Val Loss | Replikasi Val Macro F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.38 | 1.3567 | 0.4202 | 1.0653 | 0.5727 |
| **2** | 0.56 | 0.9748 | 0.5709 | 0.8978 | 0.6287 |
| **3** | 0.64 | 0.8376 | 0.6523 | 0.8189 | 0.6528 |
| **4** *(Best)* | 0.67 | 0.7513 | **0.6794** | **0.7737** | **0.6590** |

### 4. Perbandingan Metrik per Kelas Emosi (Replikasi Table VI — Test Set, `N=350`)

| Kelas Emosi | Paper Precision | Paper Recall | Paper F1 | Replikasi Precision | Replikasi Recall | Replikasi F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Love** | 0.84 | 0.83 | **0.83** | 0.78 | 0.87 | **0.82** |
| **Happy** | 0.81 | 0.81 | **0.81** | 0.81 | 0.71 | **0.76** |
| **Sadness** | 0.58 | 0.78 | **0.66** | 0.61 | 0.59 | **0.60** |
| **Anger** | 0.65 | 0.61 | **0.63** | 0.55 | 0.66 | **0.60** |
| **Fear** | 0.63 | 0.58 | **0.60** | 0.52 | 0.44 | **0.48** |
| **Macro Average** | **0.70** | **0.72** | **0.71** | **0.65** | **0.65** | **0.65** *(65.17%)* |

> **Insight Utama (BASELINE — Reproduksi Paper):**
> - Pola hasil reproduksi konsisten dengan paper asli: kelas emosi positif (**Love** `0.82` dan **Happy** `0.76`) mencapai F1 tertinggi karena fitur leksikal pujian/rekomendasi lebih tegas, sedangkan tiga emosi negatif (**Sadness** `0.60`, **Anger** `0.60`, dan terutama **Fear** `0.48`) paling sering saling tertukar.
> - Tren *Train Macro F1* per epoch (`0.42 → 0.57 → 0.65 → 0.68`) sangat mirip dengan **Table V** paper (`0.38 → 0.56 → 0.64 → 0.67`) dan masih terus menanjak pada epoch ke-4, menandakan ruang perbaikan yang besar pada eksperimen lanjutan (misalnya tanpa *undersampling*, penyesuaian optimizer/scheduler, dan peningkatan arsitektur).

---

## Referensi & Sitasi

1. **Paper Utama**:
   ```bibtex
   @inproceedings{richard2023emotion,
     title     = {Emotion Recognition Model using Product Review from Indonesia Marketplace},
     author    = {Richard and Andres, Jomari Rasheed and Soetandar, Jason Pratama and Sutoyo, Rhio and Riza, Hammam},
     booktitle = {2023 2nd International Conference on Computer System, Information Technology, and Electrical Engineering (COSITE)},
     year      = {2023},
     publisher = {IEEE},
     doi       = {10.1109/COSITE60233.2023.10249811}
   }
   ```
2. **Pre-trained Model**: [IndoBERT (`indobenchmark/indobert-base-p1`)](https://huggingface.co/indobenchmark/indobert-base-p1) — Wilie et al. (2020), *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*.
3. **Kamus Normalisasi Slang**: [Kamus Alay Indonesia (`nasalsabila/kamus-alay`)](https://github.com/nasalsabila/kamus-alay) — Salsabila et al. (2018).
4. **Dataset**: **PRDECT-ID** (*Product Reviews Dataset for Emotions Classification Tasks - Indonesian*), Sutoyo et al. (2022).
