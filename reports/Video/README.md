# Video Presentasi — Tugas Besar Deep Learning

[![YouTube](https://img.shields.io/badge/YouTube-Tonton%20Video%20Presentasi-FF0000?logo=youtube&logoColor=white)](https://youtu.be/me3q0_qC2bA)

**Judul Proyek:** *Emotion Recognition Model using Product Review from Indonesia Marketplace* (PRDECT-ID & IndoBERT)

---

## Tautan Video YouTube

- **YouTube:** [https://youtu.be/me3q0_qC2bA](https://youtu.be/me3q0_qC2bA)

---

## Penjelasan Singkat Video

Video ini memaparkan hasil replikasi dan pengembangan penelitian **Richard et al. (IEEE COSITE 2023)** untuk mengklasifikasikan ulasan produk marketplace Indonesia (**PRDECT-ID**, 5.400 ulasan Tokopedia) ke dalam **5 kelas emosi dasar Shaver** (*Love*, *Happy*, *Anger*, *Sadness*, dan *Fear*) menggunakan **`indobenchmark/indobert-base-p1`**.

Pokok bahasan yang dijelaskan di dalam video:
1. **Latar Belakang & Dataset PRDECT-ID:** Karakteristik bahasa ulasan yang informal (slang, tanda baca ekspresif, huruf kapital, emoji) serta ketimpangan distribusi kelas (*class imbalance*).
2. **Replikasi Baseline (B0):** Perbandingan baseline TF-IDF (*LinearSVC*, Test Macro F1 **60,58%**) dan *fine-tuning* IndoBERT-base-p1 dengan *random undersampling* (Test Macro F1 **65,17%**), beserta identifikasi keterbatasannya.
3. **Eksperimen 1 (Perbaikan *Data-Centric* — Model Terbaik `E1c`):** Penggunaan seluruh data latih bersih bebas *data leakage* (`4.621` ulasan), *preprocessing* v2 (mempertahankan `!`/`?`, penanda huruf kapital, dan konversi emoji), serta *Class-Weighted Focal Loss* yang menaikkan Validation Macro F1 menjadi **69,07%** dan Test Macro F1 menjadi **68,43% ± 1,34%** (+5,03% di atas kontrol bebas *leakage* `E0`).
4. **Eksperimen 2 (Optimasi *Training*):** Pengujian `AdamW (lr=2e-5)`, *linear warmup* 10% + *cosine decay*, 6–8 *epoch*, dan *label smoothing* `0.1` (`E2_8`: Val **68,88%**, Test **66,76%**) yang belum melampaui `E1c` akibat *early overfitting*.
5. **Eksperimen 3 & Evaluasi *Rollback* (`E3_E1c`):** Penggantian *CLS pooler* menjadi *Mean Pooling* baik di atas resep E2 maupun saat *rollback* langsung ke `E1c` (Val **65,58%**, Test **65,54%**, turun pada 3/3 *seed*) yang membuktikan rata-rata token seragam meredam sinyal kata kunci kelas *Anger*.
6. **Kesimpulan:** Pada dataset ulasan berbahasa Indonesia berukuran menengah, perbaikan berbasis data dan *loss weighting* (`E1c`) memberikan dampak peningkatan paling besar.

---

## Tim Penyusun

**Program Studi Teknik Informatika, Fakultas Teknologi Industri, Institut Teknologi Sumatera (ITERA)**
- **Bayu Brigas Novaldi** (`123140072`) — B0 Baseline
- **Silvia** (`123140133`) — Eksperimen 1
- **Rifka Priseilla Br Silitonga** (`123140024`) — Eksperimen 2
- **Martino Kelvin** (`123140165`) — Eksperimen 3

---

## Tautan Terkait

- **Repositori GitHub (Tag `v1.0`):** [https://github.com/bayybrigas04/Tugas-Besar-Deep-Learning/tree/v1.0](https://github.com/bayybrigas04/Tugas-Besar-Deep-Learning/tree/v1.0)
- **Laporan Proyek (Google Drive):** [Folder Laporan Google Drive](https://drive.google.com/drive/folders/1StOf3K-Skb-GovmaidUk_gsDzq_zWuGs?usp=drive_link)
- **Slide Presentasi:** [`SLIDE-DL-RA-BAKC2BACK.pdf`](../Slide/SLIDE-DL-RA-BAKC2BACK.pdf)
- **Paper Rujukan (IEEE COSITE 2023):** [DOI `10.1109/COSITE60233.2023.10249811`](https://doi.org/10.1109/COSITE60233.2023.10249811)
