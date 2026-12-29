# 🌾 Deteksi & Analisis Alih Fungsi Lahan Sawah Menjadi Lahan Terbangun di Kecamatan Kuta Utara, Bali (2018–2026)

Proyek **Pengolahan Citra Digital (PCD) & Machine Learning** untuk memetakan tutupan lahan 4 kelas serta mengkuantifikasi alih fungsi lahan sawah menjadi kawasan terbangun dan lahan terbuka di **Kecamatan Kuta Utara, Kabupaten Badung, Bali** pada rentang **2018–2026**.

Pendekatan yang digunakan memadukan **20 fitur Pengolahan Citra Digital (PCD)** dari citra multitemporal **Sentinel-2 L2A (resolusi 10 m)** dan **Copernicus DEM (30 m)** dengan klasifikasi **Random Forest** tervalidasi spasial (*5-Fold StratifiedGroupKFold*) serta pasca-pemrosesan **morfologi PCD** (*Opening Rectangular* 2×2 dan *Connected Component Analysis*).

> **Repositori Terpadu (3 Aplikasi Streamlit dalam 1 Repo):**  
> Seluruh alur kerja—mulai dari validasi dataset training, validasi perubahan/transisi independen, hingga dashboard hasil pemetaan—kini tergabung dalam repositori ini:
>
> | Aplikasi | Launcher Windows | Fungsi |
> |---|---|---|
> | `app.py` | `start.bat` | Dashboard interaktif hasil pemetaan, matriks transisi & evaluasi model RF |
> | `app_validasi_sampel.py` | `start_validasi_sampel.bat` | Validasi & penambahan sampel dataset training RF 2018/2026 (mendukung mode *blind* multi-penilai) |
> | `app_validasi_transisi.py` | `start_validasi_transisi.bat` | Validasi perubahan/transisi independen 190 titik berstrata (Olofsson et al., 2014) |

---

## 📋 Daftar Isi

1. [Gambaran Metodologi & Fitur PCD](#1-gambaran-metodologi--fitur-pcd)
2. [Dataset Sampel Training Tervalidasi (4 Kelas)](#2-dataset-sampel-training-tervalidasi-4-kelas)
3. [Hasil Evaluasi Model & Eksperimen Komparatif](#3-hasil-evaluasi-model--eksperimen-komparatif)
4. [Hasil Deteksi Perubahan & Neraca Lahan Sawah (2018–2026)](#4-hasil-deteksi-perubahan--neraca-lahan-sawah-20182026)
5. [Struktur Direktori Proyek](#5-struktur-direktori-proyek)
6. [Cara Menjalankan Proyek di Lokal](#6-cara-menjalankan-proyek-di-lokal)

---

## 1. Gambaran Metodologi & Fitur PCD

### A. Skema 4 Kelas Tutupan Lahan (Kuta Utara)
1. **`1. Sawah`** — Lahan sawah aktif (fase vegetatif maupun fase genangan air/olah tanah subak).
2. **`2. Hutan / Kebun`** — Tutupan vegetasi pohon rapat/kebun campuran non-sawah.
3. **`3. Lahan Terbangun`** — Permukiman, kawasan komersial, jalan beraspal, serta klaster vila tropis.
4. **`4. Lahan Terbuka & Semak`** — Gabungan tanah terbuka, lahan konstruksi/urukan, serta semak/rumput/lahan kering.

### B. 20 Fitur Input PCD (`features_2018.tif` & `features_2026.tif`)

| Kelompok Fitur | Jumlah | Daftar Fitur |
|---|:---:|---|
| **Spektral Dasar Sentinel-2 L2A** | 6 | `B02` (Blue), `B03` (Green), `B04` (Red), `B08` (NIR), `B11` (SWIR-1), `B12` (SWIR-2) |
| **Indeks Spektral PCD** | 5 | `NDVI`, `NDBI`, `MNDWI`, `BSI`, `EVI` |
| **Tekstur Lokal (5×5 px)** | 2 | `TEX_NIR_STD5`, `TEX_NDVI_STD5` |
| **Fenologi Multitemporal Tahunan** | 5 | `NDVI_P90`, `NDVI_P10`, `NDVI_RANGE`, `LSWI_P90`, `LSWI_RANGE` |
| **Topografi (Copernicus DEM)** | 2 | `ELEVATION`, `SLOPE` |

### C. Validasi Anti *Spatial Data Leakage* & Pasca-Pemrosesan
* **Split Evaluasi:** `5-Fold StratifiedGroupKFold` berbasis blok spasial **500 m × 500 m (`block_id`)** sehingga titik latih dan titik uji tidak pernah berasal dari blok yang sama (*overlap blok = 0*).
* **Hyperparameter Tuning Terkontrol:** Grid ringkas pada `RandomForestClassifier` (`n_estimators=300`, `max_features='sqrt'`) memilih konfigurasi terbaik berdasarkan **Macro-F1** dan **Cohen's Kappa**.
* **Pasca-Pemrosesan PCD:** Peta transisi mentah disaring menggunakan operasi morfologi **Opening Rectangular 2×2** diikuti **Connected Component Analysis (CCA ≥ 5 piksel / 500 m²)** untuk mengeliminasi *salt-and-pepper noise* sambil mempertahankan klaster bangunan/vila kecil.

---

## 2. Dataset Sampel Training Tervalidasi (4 Kelas)

Seluruh titik sampel di Kecamatan Kuta Utara telah melewati proses verifikasi visual menggunakan citra sub-meter ESRI Wayback & EOX Sentinel-2 Cloudless (`0` titik tersisa berstatus *Belum*). Hanya titik berstatus **`Valid`** yang digunakan untuk melatih dan mengevaluasi model.

| Kode & Nama Kelas | 2018 — Valid | 2018 — Dihapus | 2026 — Valid | 2026 — Dihapus | Total Valid |
|---|:---:|:---:|:---:|:---:|:---:|
| `1. Sawah` | **97** *(56 blok)* | 2 | **69** *(42 blok)* | 5 | **166** |
| `2. Hutan / Kebun` | **44** *(40 blok)* | 8 | **38** *(29 blok)* | 5 | **82** |
| `3. Lahan Terbangun` | **76** *(58 blok)* | 5 | **102** *(73 blok)* | 4 | **178** |
| `4. Lahan Terbuka & Semak` | **48** *(31 blok)* | 6 | **42** *(34 blok)* | 15 | **90** |
| **Total** | **265** *(127 blok)* | **21** | **251** *(115 blok)* | **29** | **516** |

---

## 3. Hasil Evaluasi Model & Eksperimen Komparatif

### A. Ringkasan Akurasi Out-of-Fold (`5-Fold Spatial StratifiedGroupKFold`)

| Tahun | Sampel Valid | Parameter Terbaik | Overall Accuracy (OOF) | Cohen's $\kappa$ | Macro-F1 | Rata-rata per Fold |
|:---:|:---:|---|:---:|:---:|:---:|:---:|
| **2018** | 265 titik | `max_depth=None`, `min_samples_leaf=1`, `class_weight=balanced` | **80,75%** | **0,7330** | **0,7629** | 80,75% ± 2,20% |
| **2026** | 251 titik | `max_depth=None`, `min_samples_leaf=3`, `class_weight=balanced` | **86,45%** | **0,8086** | **0,8217** | 86,55% ± 5,91% |

### B. Performa per Kelas Tutupan Lahan

| Kelas | UA 2018 | PA 2018 | F1 2018 | UA 2026 | PA 2026 | F1 2026 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `1. Sawah` | 85,00% | 87,63% | 0,8629 | 93,55% | 84,06% | 0,8855 |
| `2. Hutan / Kebun` | 66,67% | 81,82% | 0,7347 | 77,50% | 81,58% | 0,7949 |
| `3. Lahan Terbangun` | 91,14% | 94,74% | 0,9290 | 95,28% | 99,02% | 0,9712 |
| `4. Lahan Terbuka & Semak` | 65,62% | 43,75% | 0,5250 | 62,79% | 64,29% | 0,6353 |

![Confusion Matrix 4 Kelas Kuta Utara](output/maps/ku_confusion_matrices.png)

### C. *Feature Importance* (Top Fitur PCD)
Fitur **fenologi multitemporal** mendominasi kedua model dalam memisahkan sawah subak musiman dari tutupan permanen maupun vila berkanopi:
- **Top 5 Tahun 2018:** `LSWI_P90` (11,22%), `NDVI_P10` (8,58%), `NDVI_P90` (6,37%), `EVI` (6,34%), `ELEVATION` (6,06%).
- **Top 5 Tahun 2026:** `NDVI_P90` (9,17%), `LSWI_P90` (8,79%), `NDVI_P10` (7,56%), `B11` (6,94%), `NDVI_RANGE` (6,68%).

![Feature Importance Kuta Utara](output/maps/ku_feature_importance.png)

### D. *Ablation Study* Skenario Fitur & Perbandingan 4 Model ML

| Skenario Fitur PCD | Jml Fitur | OA 2018 ($\kappa$) | OA 2026 ($\kappa$) |
|---|:---:|:---:|:---:|
| `S1: Spektral Dasar` | 6 | 78,11% (0,6977) | 84,06% (0,7773) |
| `S2: + Indeks Spektral` | 11 | 76,98% (0,6832) | 83,27% (0,7639) |
| `S3: + Tekstur Lokal 5x5` | 13 | 74,72% (0,6532) | 82,87% (0,7583) |
| **`S4: Lengkap + Fenologi & Topografi`** | **20** | **80,75% (0,7330)** | **86,45% (0,8086)** |

| Algoritma Klasifikasi (20 Fitur) | OA 2018 ($\kappa$ / Macro-F1) | OA 2026 ($\kappa$ / Macro-F1) |
|---|:---:|:---:|
| **`Random Forest (Tuned)`** | 80,75% (0,7330 / 0,7629) | **86,45% (0,8086 / 0,8217)** |
| `Extra Trees (300 trees)` | **81,89% (0,7456 / 0,7704)** | 85,66% (0,7962 / 0,8030) |
| `SVM (RBF + StandardScaler)` | 78,49% (0,7021 / 0,7413) | 82,47% (0,7521 / 0,7658) |
| `Decision Tree (CART)` | 75,09% (0,6525 / 0,6978) | 78,49% (0,6948 / 0,7099) |

![Ablation Study dan Perbandingan Model](output/maps/ku_ablation_and_models.png)

---

## 4. Hasil Deteksi Perubahan & Neraca Lahan Sawah (2018–2026)

### A. Neraca Lahan Sawah Kecamatan Kuta Utara

| Metrik | Nilai | Satuan |
|---|---:|:---:|
| Luas Wilayah Valid Kuta Utara | **3.448,70** | Ha |
| Sawah Baseline 2018 | **816,12** | Ha |
| Sawah Eksisting 2026 *(irisan piksel valid)* | **369,06** | Ha |
| Sawah Bertahan (`2018 -> 2026`) | **247,48** | Ha |
| Total Sawah Hilang *(semua transisi)* | **568,64** | Ha |
| `Sawah -> Lahan Terbangun` *(Raw / Sebelum Morfologi)* | **244,88** | Ha |
| `Sawah -> Lahan Terbuka & Semak` *(Raw / Sebelum Morfologi)* | **259,47** | Ha |
| **`Sawah -> Lahan Terbangun` *(Morphed Rect 2×2 + CCA ≥ 5 px)*** | **100,20** | **Ha** |
| **`Sawah -> Lahan Terbuka & Semak` *(Morphed Rect 2×2 + CCA ≥ 5 px)*** | **119,26** | **Ha** |
| **Total Konversi Sawah ke Terbangun/Terbuka *(Morphed)*** | **219,46** | **Ha** |
| Jumlah Klaster Poligon Konversi *(Morphed)* | **1.165** | Klaster |
| Laju Konversi `Sawah -> Terbangun` *(Morphed)* | **12,53** | Ha/tahun |
| Persentase Sawah 2018 Menjadi Terbangun *(Morphed)* | **12,28** | % |

### B. Matriks Transisi Tutupan Lahan 4×4 (`2018 → 2026`, dalam Hektar)

| Kelas 2018 \ 2026 | Sawah | Hutan / Kebun | Lahan Terbangun | Lahan Terbuka & Semak | Total 2018 (Ha) | Proporsi 2018 (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Sawah** | **247,48** | 64,29 | **244,88** | **259,47** | 816,12 | 23,66% |
| **Hutan / Kebun** | 49,87 | **240,74** | 174,80 | 211,58 | 676,99 | 19,63% |
| **Lahan Terbangun** | 30,06 | 15,11 | **1.251,20** | 57,85 | 1.354,22 | 39,27% |
| **Lahan Terbuka & Semak** | 41,65 | 38,56 | 340,54 | **180,62** | 601,37 | 17,44% |

### C. Perbandingan dengan PCD Rule-Based (Pra-ETS) di Kuta Utara

| Perbandingan | PCD Rule-Based (Pra-ETS) | RF Kuta Utara (Morphed) | Overlap | IoU |
|---|---:|---:|---:|---:|
| `RF: Sawah -> Lahan Terbangun` | 114,57 Ha *(277 klaster)* | 100,20 Ha | 12,33 Ha | 0,0609 |
| `RF: Sawah -> Terbangun + Terbuka & Semak` | 114,57 Ha *(277 klaster)* | 219,46 Ha *(1.165 klaster)* | 24,30 Ha | 0,0785 |

| Peta Tutupan Lahan 2018 vs 2026 | Peta Alih Fungsi Sawah Kuta Utara |
|:---:|:---:|
| ![Tutupan Lahan Kuta Utara 2018 vs 2026](output/maps/ku_lulc_2018_vs_2026.png) | ![Peta Alih Fungsi Sawah Kuta Utara](output/maps/ku_conversion_map.png) |

---

## 5. Struktur Direktori Proyek

```text
Deteksi-Alih-Fungsi-Lahan-Sawah-Badung-Bali/
├── app.py                                  # Dashboard interaktif hasil pemetaan Kuta Utara (Offline Viewer)
├── app_validasi_sampel.py                  # Aplikasi validasi & tambah sampel training RF (2018 & 2026)
├── app_validasi_transisi.py                # Aplikasi validasi perubahan/transisi independen (190 titik Olofsson)
├── config.py                               # Parameter path, kelas LULC, fitur PCD, grid master & URL basemap
├── requirements.txt                        # Daftar pustaka Python terpadu untuk ketiga aplikasi
├── start.bat                               # Launcher Windows: Dashboard hasil (app.py)
├── start_validasi_sampel.bat               # Launcher Windows: Validasi sampel training (app_validasi_sampel.py)
├── start_validasi_transisi.bat             # Launcher Windows: Validasi transisi independen (app_validasi_transisi.py)
├── .gitignore
├── README.md
├── data/
│   ├── boundary/
│   │   ├── kuta_utara_boundary.geojson     # Poligon batas resmi Kecamatan Kuta Utara
│   │   ├── badung_boundary.geojson         # Batas Kabupaten Badung
│   │   └── badung_kecamatan.geojson        # Batas 6 kecamatan di Kabupaten Badung
│   ├── training/
│   │   ├── kuta_utara_samples_2018.geojson # 286 sampel 2018 (di main: 265 Valid, 21 Dihapus; di ivan/mario: reset blind 0/286)
│   │   └── kuta_utara_samples_2026.geojson # 280 sampel 2026 (di main: 251 Valid, 29 Dihapus; di ivan/mario: reset blind 0/280)
│   ├── validation/
│   │   └── kuta_utara_transition_validation.geojson # 190 titik transisi Olofsson (di main: 164 Valid, 26 Ditolak; di ivan/mario: 0/190)
│   ├── results/
│   │   ├── ku_conversion_polygons.geojson  # Poligon klaster indikasi perubahan lahan sawah Kuta Utara
│   │   └── conversion_polygons.geojson     # Arsip vektor Rule-Based (pembanding)
│   └── rf/                                 # Raster GeoTIFF lokal (*.tif diabaikan Git karena >100 MB)
├── models/
│   ├── rf_kuta_utara_2018.joblib           # Model Random Forest terlatih tahun 2018
│   └── rf_kuta_utara_2026.joblib           # Model Random Forest terlatih tahun 2026
├── output/
│   ├── maps/                               # Gambar publikasi 300 DPI (ku_*.png)
│   └── statistics/                         # Tabel CSV metrik, Olofsson & eksperimen revisi SINTA 2 (sinta2/)
└── scripts/
    ├── 01_download_boundary.py             # Unduh batas wilayah administratif
    ├── 07_download_data_rf.py              # Unduh komposit Sentinel-2 L2A & Copernicus DEM
    ├── 08_extract_features_rf.py           # Ekstraksi 20 fitur PCD, tekstur & fenologi
    ├── 12_generate_samples_kuta_utara.py   # Generasi awal titik sampel berstrata Kuta Utara
    ├── 13_train_predict_rf_kuta_utara.py   # Pipeline training, CV, ablation, prediksi & ekspor 300 DPI
    ├── 14_generate_transition_validation_samples.py # Generasi 190 titik validasi transisi 8 strata
    └── 15_run_sinta2_revisions.py          # Eksperimen Nested Spatial CV, Olofsson & ablasi terpisah
```

---

## 6. Cara Menjalankan Proyek di Lokal

> **Catatan:** Seluruh file hasil olahan akhir (`.joblib`, `.geojson`, tabel `.csv`, dan 5 gambar 300 DPI) sudah tersedia di dalam repository ini, sehingga Anda dapat **langsung menjalankan Dashboard Streamlit** tanpa perlu mengunduh ulang citra satelit ratusan megabyte.

### Prasyarat
- **Python 3.10+** (saat instalasi di Windows, centang **"Add Python to PATH"**).
- **Git** (atau gunakan fitur **Download ZIP** di GitHub).
- **Koneksi internet** untuk menginstal paket Python saat setup awal dan memuat basemap ESRI/OSM pada peta interaktif.

### A. Menjalankan Dashboard Streamlit (Mode Offline Viewer)

#### 1. Download Repository ke Lokal
```bash
git clone https://github.com/Order999/deteksi-alih-fungsi-sawah-kuta-utara.git
cd deteksi-alih-fungsi-sawah-kuta-utara
```

#### 2. Buat *Virtual Environment* & Instal Dependensi
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Jika menggunakan **Command Prompt / CMD**, aktivasi dengan `venv\Scripts\activate.bat`.)*

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 3. Jalankan Salah Satu dari 3 Aplikasi Streamlit
Satu *virtual environment* (`venv`) yang sama dapat menjalankan ketiga aplikasi berikut:

| Aplikasi | Klik 2× (Windows) | Perintah Terminal |
|---|---|---|
| **Dashboard Hasil & Analisis** | `start.bat` | `streamlit run app.py` |
| **Validasi Dataset Training (2018 & 2026)** | `start_validasi_sampel.bat` | `streamlit run app_validasi_sampel.py` |
| **Validasi Perubahan / Transisi (190 titik)** | `start_validasi_transisi.bat` | `streamlit run app_validasi_transisi.py` |

Buka browser pada **`http://localhost:8501`** setelah menjalankan perintah di atas.

---

### B. Alur Validasi Independen Multi-Penilai (3 Anggota via Branch Git)

Untuk menghindari bias penafsiran tunggal, repositori ini menyediakan 3 branch terpisah:
- **`main`** — Validasi oleh **Devi** (dataset training & validasi transisi sudah terisi).
- **`ivan`** — Validasi independen *blind* oleh **Ivan** (`0/286` sampel 2018, `0/280` sampel 2026, `0/190` titik transisi).
- **`mario`** — Validasi independen *blind* oleh **Mario** (`0/286` sampel 2018, `0/280` sampel 2026, `0/190` titik transisi).

Langkah untuk anggota penilai (**Ivan** / **Mario**):
```bash
# Clone branch masing-masing (ganti 'ivan' dengan 'mario' sesuai nama)
git clone -b ivan https://github.com/Order999/deteksi-alih-fungsi-sawah-kuta-utara.git
cd deteksi-alih-fungsi-sawah-kuta-utara
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Validasi dataset training (2018 & 2026, mode blind)
streamlit run app_validasi_sampel.py

# 2. Validasi perubahan / transisi independen (190 titik, mode blind)
streamlit run app_validasi_transisi.py
```
Setelah selesai memvalidasi, kirim hasil kembali ke branch masing-masing:
```bash
git add data/training/kuta_utara_samples_2018.geojson data/training/kuta_utara_samples_2026.geojson data/validation/kuta_utara_transition_validation.geojson
git commit -m "Hasil validasi sampel training dan transisi"
git push origin ivan   # atau: git push origin mario
```

---

### C. Menjalankan Ulang Pipeline Training dari Awal *(Opsional)*

Jika Anda ingin mengulang proses unduh citra Sentinel-2 L2A, ekstraksi 20 fitur PCD, hingga melatih ulang model Random Forest dan menghasilkan ulang seluruh tabel/grafik 300 DPI (membutuhkan ruang disk ~1,2 GB untuk file GeoTIFF lokal):

```bash
python scripts/07_download_data_rf.py
python scripts/08_extract_features_rf.py
python scripts/13_train_predict_rf_kuta_utara.py
```
*(Catatan: Jangan menjalankan `scripts/12_generate_samples_kuta_utara.py` jika tidak ingin menimpa dataset `data/training/kuta_utara_samples_*.geojson` yang sudah divalidasi.)*
