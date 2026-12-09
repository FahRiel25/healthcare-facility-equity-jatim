<div align="center">

# Analisis dan Klasifikasi Tingkat Kecukupan Fasilitas Kesehatan di Kabupaten/Kota Provinsi Jawa Timur

![SDG 3](https://img.shields.io/badge/SDG-3%20Good%20Health%20and%20Well--Being-4C9F38)
![SDG 10](https://img.shields.io/badge/SDG-10%20Reduced%20Inequalities-E5243B)
![Python](https://img.shields.io/badge/Python-Machine%20Learning-blue)
![Learning](https://img.shields.io/badge/Approach-Unsupervised%20Learning-orange)

**Proyek Mata Kuliah Data Science — Politeknik Negeri Madiun**

</div>

## 1. Deskripsi Proyek

Proyek ini menganalisis kemiripan karakteristik ketersediaan fasilitas dan tenaga kesehatan pada 38 kabupaten/kota di Provinsi Jawa Timur selama periode 2018–2025. Analisis dilakukan dengan mempertimbangkan jumlah penduduk, jumlah kecamatan, dan luas wilayah sehingga perbandingan tidak hanya didasarkan pada jumlah fasilitas secara absolut.

Pendekatan yang digunakan adalah **unsupervised learning (clustering)**. Tiga pendekatan model dibandingkan, yaitu **K-Means** sebagai baseline, **Gaussian Mixture Model (GMM)** sebagai model machine learning lanjutan, serta **Deep Autoencoder + K-Means** sebagai model deep learning. Pada pendekatan deep learning, Autoencoder mempelajari representasi laten dari sembilan fitur numerik, kemudian K-Means mengelompokkan representasi tersebut.

Proyek disusun mengikuti tahapan ML Lifecycle **L-M-O-P** (*Learning Problem, Model Design, Optimization, Predict & Evaluate*).

> **Batasan interpretasi:** hasil clustering menunjukkan kemiripan pola pada indikator yang digunakan. Hasil ini bukan pengukuran langsung kualitas pelayanan, keterjangkauan geografis, atau bukti mutlak tingkat pemerataan fasilitas kesehatan. Interpretasi klaster perlu didukung oleh analisis profil klaster.

## 2. Informasi Kelompok

| Informasi | Keterangan |
|---|---|
| Anggota 1 | Muhsyam Fahriel Septiansyah — 244311021 |
| Anggota 2 | Dila Alif Regita — 244311010 |
| Program Studi | D4 Teknologi Rekayasa Perangkat Lunak |
| Kelas | 5A |
| Mata Kuliah | Data Science |
| Dosen Pengampu | Gus Nanang Syaifuddiin, S.Kom., M.Kom. |
| Tahun Akademik | 2026/2027 |
| Repository | [healthcare-facility-equity-jatim](https://github.com/FahRiel25/healthcare-facility-equity-jatim) |

## 3. Latar Belakang dan Tujuan

Jumlah fasilitas kesehatan yang besar belum tentu menunjukkan ketersediaan yang memadai apabila jumlah penduduk yang harus dilayani juga besar. Selain itu, perbedaan luas wilayah dan jumlah kecamatan dapat memengaruhi persebaran serta konsentrasi fasilitas kesehatan.

Tujuan proyek ini adalah:

1. Mengintegrasikan data fasilitas kesehatan, tenaga kesehatan, dan kependudukan kabupaten/kota di Jawa Timur.
2. Membentuk indikator rasio dan kepadatan untuk membandingkan ketersediaan layanan kesehatan antarwilayah.
3. Membandingkan hasil clustering K-Means, GMM, dan Deep Autoencoder + K-Means.
4. Mengevaluasi hasil pengelompokan menggunakan metrik clustering dan metrik rekonstruksi Autoencoder.
5. Menghasilkan informasi awal mengenai kemiripan karakteristik wilayah yang dapat mendukung analisis pemerataan layanan kesehatan.

### Keterkaitan dengan SDGs

- **SDG 3 — Good Health and Well-being, Target 3.8:** mendukung analisis ketersediaan fasilitas dan tenaga kesehatan sebagai bagian dari pembahasan akses terhadap pelayanan kesehatan esensial.
- **SDG 10 — Reduced Inequalities:** membantu mengidentifikasi perbedaan karakteristik ketersediaan layanan kesehatan antarwilayah.

Kontribusi proyek bersifat analitis dan tidak menggantikan penilaian kebijakan atau standar pelayanan kesehatan.

## 4. Dataset

### Sumber data

Data sekunder dikumpulkan dari sumber resmi berikut:

- [BPS Provinsi Jawa Timur](https://jatim.bps.go.id/) — data penduduk, fasilitas kesehatan, tenaga kesehatan, serta data wilayah.
- [Dinas Kesehatan Provinsi Jawa Timur](https://dinkes.jatimprov.go.id/) — publikasi Profil Kesehatan Provinsi Jawa Timur, termasuk data tempat tidur rumah sakit.

### Cakupan dataset

| Karakteristik | Keterangan |
|---|---|
| Wilayah | 38 kabupaten/kota di Provinsi Jawa Timur |
| Periode | 2018–2025 |
| Jumlah observasi | 304 baris (38 wilayah × 8 tahun) |
| Dataset terintegrasi | 12 kolom |
| Dataset setelah feature engineering | 304 baris × 11 kolom |
| Jenis data | Tabular |
| Tipe pembelajaran | Unsupervised Learning |

### Fitur untuk clustering

Sembilan fitur numerik yang digunakan sebagai input model adalah:

| No. | Fitur | Deskripsi |
|---:|---|---|
| 1 | `rasio_tt_per_1000_penduduk` | Tempat tidur rumah sakit per 1.000 penduduk |
| 2 | `rasio_dokter_per_1000_penduduk` | Dokter per 1.000 penduduk |
| 3 | `rasio_perawat_per_1000_penduduk` | Perawat per 1.000 penduduk |
| 4 | `rasio_bidan_per_1000_penduduk` | Bidan per 1.000 penduduk |
| 5 | `rasio_puskesmas_per_kecamatan` | Jumlah Puskesmas dibandingkan jumlah kecamatan |
| 6 | `rasio_puskesmas_per_30rb_penduduk` | Jumlah Puskesmas per 30.000 penduduk |
| 7 | `rasio_posyandu_per_1000_penduduk` | Posyandu per 1.000 penduduk |
| 8 | `kepadatan_puskesmas_per_100km2` | Puskesmas per 100 km² |
| 9 | `kepadatan_rs_per_100km2` | Rumah sakit per 100 km² |

`Kabupaten_Kota` dan `Tahun` dipertahankan sebagai metadata identifikasi observasi, bukan sebagai fitur masukan clustering.

## 5. Metodologi

### 5.1 Data Preparation

Tahapan persiapan data meliputi:

1. **Data cleaning:** penyesuaian struktur kolom, normalisasi nama wilayah, penyesuaian format numerik dan satuan, penanganan nilai kosong, serta pemeriksaan duplikasi.
2. **Integrasi data:** penggabungan data berdasarkan kabupaten/kota dan tahun.
3. **Feature engineering:** pembentukan sembilan indikator rasio dan kepadatan.
4. **Feature selection:** analisis korelasi Pearson dan Spearman pada training set. Kesembilan fitur tetap dipertahankan karena masing-masing merepresentasikan aspek indikator yang relevan.
5. **Data transformation:** standardisasi sembilan fitur menggunakan `StandardScaler`.
6. **Data splitting:** pembagian data berdasarkan kelompok kabupaten/kota untuk mencegah observasi dari wilayah yang sama tersebar di subset berbeda.

### 5.2 Pembagian Data

Pembagian menggunakan pendekatan *Group-based Data Splitting* dengan `GroupShuffleSplit` dan `random_state=42`.

| Subset | Jumlah wilayah | Jumlah observasi |
|---|---:|---:|
| Training | 26 | 208 |
| Validation | 6 | 48 |
| Test | 6 | 48 |
| **Total** | **38** | **304** |

Setiap kabupaten/kota beserta delapan tahun pengamatannya ditempatkan secara utuh pada satu subset. `StandardScaler` hanya di-fit pada training set, kemudian parameter yang sama digunakan untuk mentransformasikan validation dan test set.

### 5.3 Model yang Dibandingkan

#### 1. K-Means — Baseline

K-Means mengelompokkan observasi berdasarkan jarak terhadap centroid. Model ini digunakan sebagai pendekatan dasar untuk melihat struktur kelompok pada sembilan fitur yang telah distandardisasi.

#### 2. Gaussian Mixture Model (GMM) — Advanced

GMM memodelkan data sebagai campuran beberapa distribusi Gaussian dan menggunakan pendekatan probabilistik untuk memperkirakan keanggotaan observasi pada setiap komponen. Model ini menjadi pembanding terhadap pendekatan berbasis centroid.

#### 3. Deep Autoencoder + K-Means — Deep Learning

Deep Autoencoder terdiri atas encoder dan decoder. Encoder memetakan sembilan fitur masukan ke representasi laten berdimensi lebih rendah, sedangkan decoder merekonstruksi kembali fitur masukan. Representasi dari encoder kemudian digunakan oleh K-Means untuk proses clustering.

Arsitektur Autoencoder yang dijelaskan dalam laporan menggunakan susunan layer:

`9 → 16 → 8 → 4 → 8 → 16 → 9`

Komponen yang digunakan meliputi Batch Normalization, Dropout, dan regularisasi L2.

### 5.4 Optimasi Deep Autoencoder

Eksperimen dilakukan untuk membandingkan konfigurasi arsitektur dan parameter pelatihan. Ringkasan konfigurasi yang tercantum dalam laporan:

| Konfigurasi | Learning rate | Batch size | Latent dimension | Regularisasi |
|---|---:|---:|---:|---|
| EXP-1 | 0.01 | 32 | 4 | Tanpa Dropout dan L2 |
| EXP-2 | 0.001 | 16 | 4 | Dropout 0.1, L2 1e-4, Batch Normalization |
| EXP-3 | 0.001 | 16 | 3 | Dropout 0.1, L2 1e-4, Batch Normalization |

Konfigurasi pelatihan menggunakan optimizer Adam dan loss Mean Squared Error (MSE). Mean Absolute Error (MAE) digunakan sebagai metrik tambahan. Pelatihan juga menggunakan mekanisme Early Stopping.

**Kesimpulan eksperimen pada validation:**

- **EXP-2** dipilih sebagai konfigurasi terbaik untuk pengelompokan dua klaster (`k=2`) berdasarkan kestabilan GroupKFold dan kualitas pemisahan klaster.
- **EXP-3** lebih sesuai untuk pengelompokan tiga klaster (`k=3`) karena mempertahankan ketiga klaster tetap aktif pada data validation.
- EXP-1 menghasilkan Silhouette Score tertinggi pada `k=2`, tetapi variasi hasil GroupKFold lebih besar dan mengalami cluster collapse pada `k=3`.

EXP-2 merupakan konfigurasi eksperimen **Deep Autoencoder + Latent K-Means**, bukan algoritma GMM. Model K-Means dan GMM tetap merupakan dua pendekatan pembanding yang terpisah dalam perbandingan tiga model.

## 6. Evaluasi

Evaluasi menggunakan metrik yang sesuai dengan karakteristik unsupervised clustering dan Autoencoder.

| Metrik | Kegunaan | Interpretasi |
|---|---|---|
| Reconstruction MSE | Mengukur kesalahan rekonstruksi Autoencoder | Lebih rendah menunjukkan rekonstruksi lebih dekat dengan input |
| MAE | Mengukur rata-rata kesalahan absolut rekonstruksi | Lebih rendah menunjukkan kesalahan absolut lebih kecil |
| Silhouette Score | Mengukur kekompakan dan pemisahan klaster | Lebih tinggi lebih baik |
| Davies-Bouldin Index (DBI) | Mengukur kemiripan antar-klaster | Lebih rendah lebih baik |
| Calinski-Harabasz Index (CHI) | Mengukur rasio dispersi antar- dan intra-klaster | Lebih tinggi umumnya lebih baik |
| Active Clusters | Memeriksa jumlah klaster yang memiliki anggota | Semua klaster yang direncanakan sebaiknya memiliki anggota |

### Ringkasan hasil eksperimen Deep Autoencoder pada validation

| Eksperimen | GroupKFold Validation MSE (Mean ± Std) | Full Validation MSE | Silhouette `k=2` | DBI `k=2` | Kondisi `k=3` |
|---|---:|---:|---:|---:|---|
| EXP-1 | 0.38487 ± 0.19748 | 0.46259 | 0.87369 | 0.25297 | Cluster collapse (2/3 aktif) |
| EXP-2 | **0.37249 ± 0.11936** | 0.56831 | 0.86688 | **0.22741** | Cluster collapse (2/3 aktif) |
| EXP-3 | 0.37258 ± 0.13954 | 0.56249 | 0.68231 | 0.53686 | 3/3 klaster aktif; Silhouette 0.61130 dan DBI 0.62588 |

**Interpretasi:** EXP-2 memiliki rata-rata Validation MSE GroupKFold dan standar deviasi terendah, serta DBI terbaik pada `k=2`. EXP-1 memiliki Full Validation MSE dan Silhouette `k=2` yang lebih baik, sedangkan EXP-3 unggul dalam mempertahankan tiga klaster aktif pada `k=3`. Oleh karena itu, pemilihan konfigurasi bergantung pada jumlah klaster dan kriteria evaluasi.

> Nilai pada tabel ini merupakan hasil eksperimen dan evaluasi validation. Jangan menafsirkannya sebagai metrik test set. Test set disiapkan terpisah untuk evaluasi akhir dan tidak digunakan untuk tuning model.

### Perbandingan Tiga Model pada Test Set

Evaluasi akhir dilakukan pada test set yang terdiri atas **48 observasi dari 6 kabupaten/kota** yang tidak digunakan dalam proses pelatihan maupun pemilihan konfigurasi. Ketiga pendekatan dibandingkan menggunakan fitur dan metrik clustering yang sama.

| Model | Klaster Aktif | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Calinski-Harabasz Index (↑) | Posisi hasil |
|---|---:|---:|---:|---:|---|
| K-Means (Baseline) | 2 | 0.4845 | 0.9945 | 44.6053 | Pembanding baseline |
| Gaussian Mixture Model (GMM) | 2 | 0.5126 | **0.6356** | 36.7927 | DBI terbaik |
| **Deep Autoencoder + K-Means** | **2** | **0.5346** | 0.8193 | **59.3119** | **Hasil terbaik secara keseluruhan** |

Keterangan: tanda panah menunjukkan arah metrik yang lebih baik. Silhouette dan Calinski-Harabasz yang lebih tinggi umumnya menunjukkan pemisahan klaster yang lebih baik, sedangkan Davies-Bouldin yang lebih rendah menunjukkan klaster yang lebih kompak dan terpisah.

**Kesimpulan perbandingan:** berdasarkan hasil test set, **Deep Autoencoder + K-Means menunjukkan hasil terbaik secara keseluruhan** karena memperoleh Silhouette Score tertinggi (0.5346) dan Calinski-Harabasz Index tertinggi (59.3119) dibandingkan K-Means dan GMM. Hasil ini menunjukkan bahwa representasi laten yang dipelajari Autoencoder membantu menghasilkan pengelompokan dengan pemisahan yang relatif lebih baik pada dua dari tiga metrik utama.

Meskipun demikian, GMM memperoleh Davies-Bouldin Index terendah (0.6356), sehingga GMM memiliki keunggulan pada aspek kekompakan dan pemisahan berdasarkan metrik tersebut. Dengan demikian, Deep Autoencoder tidak unggul pada seluruh metrik, tetapi menjadi pendekatan dengan hasil paling baik jika mempertimbangkan ketiga metrik secara bersama-sama. K-Means berfungsi sebagai baseline pembanding.

Distribusi anggota klaster pada test set adalah sebagai berikut:

| Model | Cluster 0 | Cluster 1 |
|---|---:|---:|
| K-Means | 32 | 16 |
| GMM | 40 | 8 |
| Deep Autoencoder + K-Means | 33 | 15 |

Ketiga model membentuk dua klaster aktif. Distribusi tersebut memperlihatkan bahwa GMM menghasilkan pembagian anggota yang lebih tidak seimbang dibandingkan dua pendekatan lainnya. Nomor klaster (Cluster 0 dan Cluster 1) merupakan identitas keluaran algoritma, bukan urutan tingkat kecukupan. Penamaan seperti rendah atau tinggi hanya boleh diberikan setelah analisis profil klaster.

**Hubungan hasil test dengan pemilihan EXP-2:** EXP-2 merupakan konfigurasi eksperimen Deep Autoencoder yang dipilih dalam laporan berdasarkan kestabilan GroupKFold dan kualitas clustering pada validation untuk k=2. Hasil perbandingan test di atas menunjukkan performa pendekatan Deep Autoencoder + K-Means sebagai model deep learning pada evaluasi akhir. Angka-angka tersebut tidak boleh dianggap sebagai bukti bahwa EXP-2 secara spesifik memperoleh metrik test yang sama, kecuali artefak yang dievaluasi memang dipastikan berasal dari EXP-2. Test set juga tidak digunakan untuk melakukan tuning ulang.

## 7. Hasil dan Kontribusi

Hasil clustering dapat digunakan sebagai bahan analisis awal untuk mengetahui kemiripan karakteristik fasilitas dan tenaga kesehatan antar kabupaten/kota di Jawa Timur. Profil klaster dapat membantu menunjukkan wilayah yang perlu dianalisis lebih lanjut terkait ketersediaan fasilitas kesehatan.

Proyek ini mendukung pembahasan SDG 3 Target 3.8 dan SDG 10 melalui analisis berbasis data agregat wilayah. Namun, hasil clustering tidak secara langsung mengukur mutu pelayanan, waktu tempuh, akses geografis, atau kebutuhan kesehatan masyarakat secara menyeluruh.

## 8. Struktur Repository

Struktur direktori utama yang digunakan dalam proyek:

```text
healthcare-facility-equity-jatim/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── Formulir Pengajuan Ide.md
│   ├── Laporan_Proyek_ML_LMOP.md
│   └── Proposal Proyek Data Science.docx
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 03_model_design_advanced_ml.ipynb
│   ├── 04_deep_learning_design.ipynb
│   ├── 04_tuning_baseline_ml.ipynb
│   ├── 04_tuning_advanced_ml.ipynb
│   └── 05_deep_learning_optimization.ipynb
├── streamlit/
├── requirements.txt
├── .gitignore
└── README.md
```

Nama dan isi berkas dapat berbeda mengikuti versi terakhir yang tersedia pada repository. Dataset mentah atau artefak model berukuran besar dapat disimpan terpisah dan tidak harus dimasukkan ke Git apabila melebihi batas penyimpanan repository.

## 9. Teknologi dan Library

Teknologi utama yang digunakan atau relevan dengan implementasi proyek:

- Python
- Pandas dan NumPy — pengolahan data
- Scikit-learn — preprocessing, data splitting, K-Means, GMM, dan evaluasi clustering
- TensorFlow / Keras — pembangunan dan pelatihan Deep Autoencoder
- Matplotlib dan Seaborn — visualisasi dan analisis data
- Streamlit — pengembangan antarmuka aplikasi

Versi library yang digunakan untuk menjalankan seluruh notebook sebaiknya mengikuti `requirements.txt` atau environment eksperimen yang disimpan bersama artefak proyek.

## 10. Menjalankan Proyek

### Persiapan environment

```bash
git clone https://github.com/FahRiel25/healthcare-facility-equity-jatim.git
cd healthcare-facility-equity-jatim

python -m venv .venv
```

Aktifkan environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

Instal dependensi apabila `requirements.txt` tersedia:

```bash
pip install -r requirements.txt
```

### Menjalankan notebook

Buka notebook melalui Jupyter:

```bash
jupyter notebook
```

Jalankan notebook sesuai urutan tahapan proyek, mulai dari data understanding dan preparation, model design, hingga optimasi Deep Autoencoder.

### Menjalankan Streamlit

Apabila berkas aplikasi dan artefak model telah tersedia, jalankan aplikasi menggunakan:

```bash
streamlit run app.py
```

Pastikan file model, encoder, scaler, dan konfigurasi clustering yang digunakan aplikasi berasal dari pipeline eksperimen yang sama. Jangan mencampurkan scaler atau model dari eksperimen yang berbeda.

## 11. Batasan Penelitian

1. Data yang digunakan merupakan data agregat kabupaten/kota dan periode 2018–2025; kelengkapan serta konsistensi data mengikuti sumber publikasi.
2. Sembilan fitur menggambarkan rasio dan kepadatan, tetapi belum mencakup seluruh dimensi akses layanan kesehatan.
3. Hasil clustering bergantung pada fitur, preprocessing, konfigurasi model, dan jumlah klaster.
4. EXP-1 dan EXP-2 mengalami cluster collapse pada validation ketika menggunakan `k=3`; EXP-3 dapat mempertahankan tiga klaster aktif, tetapi kualitas pemisahannya berbeda.
5. Hasil clustering merupakan pengelompokan kemiripan indikator, bukan label baku kecukupan fasilitas kesehatan atau penilaian kualitas pelayanan.
6. Hasil penelitian tidak dapat dijadikan satu-satunya dasar pengambilan kebijakan.

## 12. Pengembangan Selanjutnya

Beberapa pengembangan yang dapat dilakukan:

- Menambah dan memperbarui data fasilitas, tenaga kesehatan, dan indikator demografi.
- Mengembangkan fitur yang mempertimbangkan akses geografis dan distribusi fasilitas yang lebih rinci.
- Melakukan optimasi hyperparameter dan pengujian kestabilan clustering lebih lanjut.
- Memperbaiki kemampuan generalisasi model pada wilayah yang belum digunakan saat pelatihan.
- Mengembangkan aplikasi Streamlit agar hasil cluster profiling dapat dieksplorasi secara interaktif.

## 13. Referensi Utama

- Badan Pusat Statistik Provinsi Jawa Timur. [https://jatim.bps.go.id/](https://jatim.bps.go.id/)
- Dinas Kesehatan Provinsi Jawa Timur. [https://dinkes.jatimprov.go.id/](https://dinkes.jatimprov.go.id/)
- United Nations. [Goal 3: Good Health and Well-being](https://sdgs.un.org/goals/goal3).
- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science, 313*(5786), 504–507. https://doi.org/10.1126/science.1127647
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/

---

<div align="center">

**Analisis Clustering Fasilitas Kesehatan Jawa Timur**  
*Data Science Project — 2026/2027*

</div>
