
## INFORMASI PROYEK

**Judul Proyek:**  
Analisis dan Clustering Tingkat Kecukupan Fasilitas Kesehatan di Kabupaten/Kota Provinsi Jawa Timur


**Anggota Kelompok:**
1. Muhsyam Fahriel Septiansyah — 244311021
2. Dila Alif Regita — 244311010

**Program Studi:** D4 Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** [Data Science]  
**Dosen Pengampu:** [Gus Nanang Syaifuddiin, S.Kom., M.Kom.]  
**Tahun Akademik:** 2026/2027  
**Link GitHub Repository:** [https://github.com/FahRiel25/healthcare-facility-equity-jatim.git]  
**Link Video Pembahasan:** [URL Video (YouTube/Drive)]  
**SDG yang Dipilih:** SDG 3 - Good Health and Well-Being  
**Target SDG yang Relevan:** Target 3.8 – mencapai cakupan kesehatan universal, termasuk akses terhadap pelayanan kesehatan esensial yang berkualitas.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang

Kesehatan merupakan salah satu aspek penting dalam pembangunan manusia. Ketersediaan fasilitas kesehatan yang memadai dapat membantu masyarakat memperoleh pelayanan kesehatan, baik untuk kebutuhan promotif, preventif, maupun kuratif. Namun, jumlah fasilitas kesehatan yang tersedia pada suatu wilayah perlu dilihat bersama dengan jumlah penduduk yang harus dilayani. Wilayah dengan jumlah fasilitas yang besar belum tentu memiliki tingkat kecukupan yang tinggi apabila jumlah penduduknya juga besar. Sebaliknya, wilayah dengan jumlah fasilitas lebih sedikit dapat memiliki rasio fasilitas terhadap penduduk yang relatif lebih baik.

Provinsi Jawa Timur terdiri atas kabupaten dan kota dengan karakteristik wilayah serta jumlah fasilitas kesehatan yang beragam. Karena data publik resmi tidak menyediakan label kategori kecukupan Perbedaan tersebut menjadi alasan penting untuk melakukan analisis tingkat kecukupan gabungan secara langsung, diperlukan pendekatan Unsupervised Machine Learning (Clustering) untuk menemukan struktur pengelompokan alami pada data tanpa bergantung pada pelabelan subjektif. Melalui pendekatan clustering, kabupaten/kota dapat dikelompokkan berdasarkan kemiripan pola rasio fasilitas dan tenaga kesehatan terhadap jumlah penduduk, kemudian diprofilkan dan diinterpretasikan menjadi kategori kecukupan Rendah, Sedang, dan Tinggi dengan mengacu pada standar pelayanan Kementerian Kesehatan dan WHO. Hasil pengelompokan ini diharapkan menjadi informasi pendukung analisis pemerataan layanan kesehatan, bukan pengganti keputusan kebijakan mutlak.

Machine learning digunakan untuk mempelajari pola dan kemiripan dari indikator fasilitas kesehatan serta karakteristik wilayah, kemudian mengelompokkan kabupaten/kota ke dalam beberapa klaster yang selanjutnya dijelaskan ke dalam kategori tingkat kecukupan. Pendekatan pengelompokan (clustering) memungkinkan perbandingan beberapa model, mulai dari model baseline, model machine learning lanjutan, hingga model deep learning. Hasil pengelompokan diharapkan menjadi informasi pendukung analisis, bukan pengganti penilaian kebijakan atau standar pelayanan kesehatan.

**Contoh referensi (berformat APA/IEEE):**
> Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

**[Jelaskan konteks dan latar belakang proyek]**

### 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Jawaban |
|---|---|
| **SDG yang dipilih** | SDG 3 – Kehidupan Sehat dan Sejahtera (*Good Health and Well-Being*). |
| **Target SDG** | Target 3.8, yaitu mencapai cakupan kesehatan universal dan akses terhadap pelayanan kesehatan esensial yang berkualitas. Target 3.c juga berkaitan sebagai konteks penguatan tenaga kesehatan. |
| **Masalah nyata** | Ketersediaan fasilitas dan tenaga kesehatan tidak selalu sama antar kabupaten/kota, sementara perbedaan jumlah penduduk dapat menyebabkan beban layanan setiap wilayah berbeda. |
| **Peran ML** | Machine learning digunakan untuk mengelompokkan kabupaten/kota berdasarkan kemiripan rasio ketersediaan fasilitas dan tenaga kesehatan terhadap jumlah penduduk secara objektif berbasis data. |
| **Indikator kontribusi** | Menghasilkan pemetaan 3 klaster tingkat kecukupan (Rendah, Sedang, Tinggi) dan profil karakteristik tiap klaster sebagai informasi awal identifikasi ketimpangan wilayah. Kontribusi bersifat tidak langsung sebagai dukungan analisis. |
| **Pertimbangan etika** | Data agregat wilayah tidak digunakan untuk mengidentifikasi individu. Hasil klasifikasi tidak boleh dianggap sebagai penilaian mutlak kualitas layanan atau sebagai dasar tunggal pengambilan keputusan. Keterbatasan cakupan, tahun, dan kualitas data perlu dijelaskan agar tidak menimbulkan kesimpulan yang menyesatkan. |

**Sumber ide:** Ide proyek berasal dari ketertarikan terhadap isu pemerataan akses layanan kesehatan di lingkungan sekitar dan keinginan memanfaatkan data terbuka untuk memetakkan kondisi antar kabupaten/kota di Provinsi Jawa Timur.
### 2.3 Ringkasan Alur Lifecycle Proyek
Proyek dimulai dari tahap **Learning Problem (L)** dengan menetapkan masalah, tujuan pengelompokan, dan mengumpulkan data fasilitas kesehatan, tenaga kesehatan, dan penduduk kabupaten/kota di Jawa Timur. Data selanjutnya diperiksa dan disiapkan melalui proses pembersihan, transformasi, pembentukan indikator, serta pembagian data. Pada tahap **Model Design (M)**, dirancang tiga pendekatan clustering: K-Means Clustering sebagai baseline, Agglomerative Hierarchical Clustering sebagai model advanced ML, dan Deep Autoencoder + Clustering (Deep Embedded Representation) sebagai model deep learning. Tahap **Optimization (O)** dilakukan melalui pencarian jumlah klaster optimal ($k$), pengaturan linkage/metrik jarak, serta pelatihan arsitektur Autoencoder (optimasi reconstruction loss, learning rate, dan batch size). Pada tahap **Predict & Evaluate (P)**, model dievaluasi menggunakan data test dengan metrik klasifikasi yang sesuai. Hasil evaluasi digunakan untuk membandingkan model dan menentukan perbaikan pada tahap sebelumnya.


---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements
1. Jumlah fasilitas kesehatan dan tenaga kesehatan antar kabupaten/kota di Provinsi Jawa Timur berpotensi berbeda, sementara jumlah penduduk yang harus dilayani juga tidak sama.
2. Jumlah fasilitas kesehatan secara langsung belum cukup untuk menggambarkan tingkat kecukupan relatif suatu wilayah tanpa mempertimbangkan jumlah penduduk dan indikator pendukung lainnya.
3. Belum tersedia label standar baku untuk mengategorikan tingkat kecukupan fasilitas kesehatan secara gabungan, sehingga diperlukan pendekatan unsupervised clustering untuk menemukan pengelompokan alami wilayah secara objektif.
4. Diperlukan perbandingan performa antara model baseline (K-Means), model machine learning lanjutan (Gaussian Mixture Model (GMM)), dan model deep learning (Deep Autoencoder + K-Means) dalam membentuk klaster yang terpisah dengan baik dan mudah diinterpretasikan.

### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka *Learning Problem*:

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | Pengelompokan (unsupervised clustering) observasi kabupaten/kota di Provinsi Jawa Timur ke dalam $k = 3$ klaster yang setelah dilakukan cluster profiling dijelaskan sebagai tingkat kecukupan Rendah, Sedang, dan Tinggi. |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | Melatih model untuk meminimalkan kesalahan klasifikasi terhadap label tingkat kecukupan yang telah ditetapkan berdasarkan indikator/aturan yang transparan. Keberhasilan dibandingkan menggunakan **macro F1-score** sebagai metrik utama, serta accuracy, precision, recall, dan confusion matrix sebagai metrik pendukung. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | Data tabular agregat kabupaten/kota di Provinsi Jawa Timur, meliputi jumlah rumah sakit, puskesmas, klinik, dokter, perawat, bidan, jumlah penduduk, serta—jika tersedia dan relevan—luas wilayah dan kepadatan penduduk. Sumber data direncanakan berasal dari BPS Provinsi Jawa Timur dan/atau portal data resmi pemerintah. Tahun dan jumlah observasi final mengikuti kelengkapan data yang berhasil dikumpulkan. |

### 3.3 Goals

Tujuan harus spesifik, terukur, dan selaras dengan problem statement.
**Contoh tujuan:**
1. Membangun model ML untuk memprediksi variabel target dengan akurasi > 80%
2. Mengukur performa tiga pendekatan model (baseline, advanced, deep learning)
3. Menentukan model terbaik berdasarkan metrik evaluasi yang relevan
4. Menghasilkan sistem yang dapat bekerja secara reproducible

> Sertakan minimal satu goal yang menunjukkan kontribusi terhadap target SDG yang dipilih (Bab 2.2).

1. Mengumpulkan dan menyusun dataset fasilitas kesehatan, tenaga kesehatan, dan jumlah penduduk pada tingkat kabupaten/kota di Provinsi Jawa Timur berdasarkan sumber data yang dapat ditelusuri.
2. Melakukan data preparation yang sesuai, termasuk pemeriksaan kelengkapan, konsistensi satuan, duplikasi, dan potensi data leakage.
3. Membangun dan membandingkan tiga pendekatan unsupervised learning, yaitu K-Means sebagai model baseline, Gaussian Mixture Model (GMM) sebagai model machine learning lanjutan, serta Deep Autoencoder + Clustering sebagai model deep learning.
4. Mengevaluasi hasil pengelompokan ketiga model menggunakan Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index.
5. Memberikan label (Rendah, Sedang, Tinggi) pada klaster yang terbentuk untuk melihat wilayah prioritas di Provinsi Jawa Timur yang selaras dengan SDG 3 Target 3.8.
6. Menyusun proyek yang dapat direproduksi melalui notebook, kode, dokumentasi, dan repository GitHub.


### 3.4 Solution Approach  **[M]**

Mahasiswa **WAJIB** menggunakan minimal **tiga model** dengan komposisi sebagai berikut:
#### **Model 1 – Baseline Model**
Model sederhana sebagai pembanding dasar.
**Pilihan model:**
- Linear Regression (untuk regresi)
- Logistic Regression (untuk klasifikasi)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Naive Bayes

**[Jelaskan model baseline yang Anda pilih dan alasannya]**

#### **Model 2 – Advanced / ML Model**
Model machine learning yang lebih kompleks.
**Pilihan model:**
- Random Forest
- Gradient Boosting (XGBoost, LightGBM, CatBoost)
- Support Vector Machine (SVM)
- Ensemble methods
- Clustering (K-Means, DBSCAN) - untuk unsupervised
- PCA / dimensionality reduction (untuk preprocessing)

**[Jelaskan model advanced yang Anda pilih dan alasannya]**

#### **Model 3 – Deep Learning Model (WAJIB)**
Model deep learning yang sesuai dengan jenis data.
**Pilihan Implementasi (pilih salah satu sesuai dataset):**
**A. Tabular Data:**
- Multilayer Perceptron (MLP) / Neural Network
- Minimum: 2 hidden layers
- Contoh: prediksi harga, klasifikasi binary/multiclass

**B. Image Data:**
- CNN sederhana (minimum 2 convolutional layers) **ATAU**
- Transfer Learning (ResNet, VGG, MobileNet, EfficientNet) - **recommended**
- Contoh: klasifikasi gambar, object detection

**C. Text Data:**
- LSTM/GRU (minimum 1 layer) **ATAU**
- Embedding + Dense layers **ATAU**
- Pre-trained model (BERT, DistilBERT, Word2Vec)
- Contoh: sentiment analysis, text classification

**D. Time Series:**
- LSTM/GRU untuk sequential prediction
- Contoh: forecasting, anomaly detection

**E. Recommender Systems:**
- Neural Collaborative Filtering (NCF)
- Autoencoder-based Collaborative Filtering
- Deep Matrix Factorization

**Minimum Requirements untuk Deep Learning:**
- ✅ Model harus training minimal 10 epochs
- ✅ Harus ada plot loss dan accuracy/metric per epoch
- ✅ Harus ada hasil prediksi pada test set
- ✅ Training time dicatat (untuk dokumentasi)

**Tidak Diperbolehkan:**
- ❌ Copy-paste kode tanpa pemahaman
- ❌ Model tidak di-train (hanya define arsitektur)
- ❌ Tidak ada evaluasi pada test set

**[Jelaskan model deep learning yang Anda pilih dan alasannya]**
#### Model 1 – Baseline Model: K-Means Clustering

K-Means dipilih sebagai model baseline karena merupakan salah satu algoritma clustering yang umum digunakan dan memiliki mekanisme pengelompokan yang relatif sederhana. Algoritma ini mengelompokkan observasi berdasarkan jarak terhadap pusat klaster (centroid). Setiap observasi akan ditempatkan pada klaster dengan centroid terdekat, kemudian posisi centroid diperbarui secara iteratif hingga proses optimasi mencapai kondisi berhenti.

Dalam proyek ini, K-Means digunakan sebagai pendekatan awal untuk mengetahui pola pengelompokan berdasarkan sembilan fitur rasio dan kepadatan fasilitas serta tenaga kesehatan yang telah distandardisasi. Pengujian jumlah klaster dilakukan untuk memperoleh konfigurasi yang sesuai dengan karakteristik data. Kualitas hasil pengelompokan dievaluasi menggunakan metrik clustering yang telah ditentukan.
#### Model 2 – Advanced / ML Model: Gaussian Mixture Model (GMM)

Gaussian Mixture Model (GMM) dipilih sebagai model machine learning lanjutan karena menggunakan pendekatan probabilistik dalam membentuk kelompok data. Berbeda dengan K-Means yang menempatkan setiap observasi berdasarkan jarak ke centroid terdekat, GMM memodelkan data sebagai kombinasi beberapa distribusi Gaussian.

GMM memperkirakan parameter distribusi, seperti bobot komponen, rata-rata, dan matriks kovarians, untuk menggambarkan struktur data. Estimasi parameter umumnya dilakukan menggunakan algoritma Expectation-Maximization (EM). Pendekatan ini memungkinkan model memperhitungkan bentuk dan sebaran kelompok data, serta menghasilkan probabilitas keanggotaan observasi pada setiap komponen.

Dalam proyek ini, GMM digunakan untuk membandingkan hasil pengelompokan probabilistik dengan pendekatan berbasis centroid pada K-Means. Pengujian dilakukan terhadap konfigurasi model yang relevan, kemudian kualitas hasil clustering dievaluasi menggunakan Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index.
#### Model 3 – Deep Learning Model: Deep Autoencoder + Clustering

Deep Autoencoder dipilih sebagai pendekatan deep learning karena mampu mempelajari representasi data melalui jaringan saraf tiruan. Autoencoder terdiri atas dua bagian utama, yaitu encoder dan decoder. Encoder bertugas memetakan data masukan ke dalam representasi laten (latent representation) dengan dimensi yang lebih ringkas, sedangkan decoder berusaha merekonstruksi kembali data masukan dari representasi tersebut.

Proses pelatihan Autoencoder dilakukan dengan meminimalkan reconstruction loss, yaitu selisih antara data masukan dan hasil rekonstruksi. Setelah model mempelajari representasi laten, hasil encoder digunakan sebagai masukan untuk proses clustering. Dengan demikian, pengelompokan dilakukan berdasarkan representasi fitur yang telah dipelajari oleh jaringan saraf tiruan.

Dalam proyek ini, pendekatan Deep Autoencoder + Clustering digunakan untuk menguji apakah representasi laten dapat membantu menemukan struktur kelompok yang lebih sesuai pada dataset. Kualitas hasil pengelompokan kemudian dibandingkan dengan K-Means dan GMM menggunakan metrik evaluasi clustering yang sama.

Catatan evaluasi model deep learning: Karena tugas yang digunakan adalah unsupervised clustering, metrik accuracy dan validation accuracy tidak digunakan sebagai ukuran keberhasilan. Proses pelatihan Autoencoder dipantau melalui reconstruction loss, sedangkan kualitas hasil clustering pada representasi laten dievaluasi menggunakan Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index. Waktu pelatihan juga dicatat sebagai bagian dari dokumentasi eksperimen.

**Batasan pendekatan:** Ketiga model digunakan untuk menemukan pola pengelompokan berdasarkan karakteristik sembilan fitur yang tersedia. Label atau kategori interpretatif seperti Rendah, Sedang, dan Tinggi tidak digunakan sebagai target pelatihan. Interpretasi dilakukan setelah proses clustering melalui analisis profil masing-masing klaster. Oleh karena itu, hasil pengelompokan menggambarkan kemiripan karakteristik indikator dalam dataset dan tidak secara langsung membuktikan kualitas, keterjangkauan, maupun pemerataan pelayanan kesehatan yang sebenarnya.

---

## 4. DATA UNDERSTANDING  **[L]**
## 4.1 Informasi Dataset

**Sumber Dataset:**

Dataset penelitian diperoleh dari dua sumber utama, yaitu:

1. **Badan Pusat Statistik (BPS) Provinsi Jawa Timur**, yang menyediakan data jumlah penduduk, fasilitas kesehatan, dan tenaga kesehatan menurut kabupaten/kota.
   - Website: https://jatim.bps.go.id/
2. **Dinas Kesehatan Provinsi Jawa Timur**, melalui publikasi Profil Kesehatan Provinsi Jawa Timur yang menyediakan data jumlah tempat tidur rumah sakit.
   - Website: https://dinkes.jatimprov.go.id/

Data yang digunakan merupakan data sekunder dengan periode pengamatan tahun 2018–2025.

**Deskripsi Dataset:**

- Jumlah baris (rows): 304
- Jumlah kolom (columns/features): 11
- Tipe data: Tabular
- Ukuran dataset: [PERLU DILENGKAPI berdasarkan ukuran file CSV]
- Format file: CSV

Dataset mencakup 38 kabupaten/kota di Provinsi Jawa Timur selama delapan tahun pengamatan, yaitu 2018 sampai 2025. Setiap baris merepresentasikan kondisi fasilitas kesehatan dan tenaga kesehatan pada satu kabupaten/kota dalam satu tahun.

Dataset utama merupakan hasil penggabungan data jumlah penduduk, fasilitas kesehatan, tempat tidur rumah sakit, dan tenaga kesehatan berdasarkan kesamaan wilayah dan tahun pengamatan. Dataset ini digunakan sebagai dasar untuk menganalisis tingkat kecukupan fasilitas kesehatan di setiap kabupaten/kota.

## 4.2 Deskripsi Fitur

Dataset utama terdiri atas 11 kolom yang memuat identitas wilayah, tahun pengamatan, serta jumlah fasilitas dan tenaga kesehatan.

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|---|---|---|---|
| Kabupaten_Kota | String | Nama kabupaten atau kota di Provinsi Jawa Timur | Kab. Pacitan |
| Tipe_Wilayah | String | Kategori administratif daerah (Kabupaten atau Kota)  | Kabupaten |
| Tahun | Integer | Tahun pengamatan data | 2018 |
| Jumlah_Rumah_Sakit | Integer | Jumlah rumah sakit umum dan rumah sakit khusus | 5 |
| Jumlah_Puskesmas | Integer | Jumlah Puskesmas pada suatu wilayah | 24 |
| Jumlah_Posyandu | Integer | Jumlah Posyandu pada suatu wilayah | 1.250 |
| Jumlah_Penduduk | Float | Jumlah penduduk pada suatu wilayah dalam satuan jiwa | 588.600 |
| Jumlah_Tempat_Tidur_RS | Integer | Jumlah tempat tidur rumah sakit, termasuk rumah sakit swasta berdasarkan sumber data | 430 |
| Jumlah_Dokter | Integer | Jumlah tenaga kesehatan kategori dokter | 150 |
| Jumlah_Perawat | Integer | Jumlah tenaga kesehatan kategori perawat | 800 |
| Jumlah_Bidan | Integer | Jumlah tenaga kesehatan kategori bidan | 500 |
| Luas_Wilayah_Km2 | Float | Luas wilayah administratif dalam satuan Km^2 | 1001.0 |
| Jumlah_Kecamatan | Integer | Jumlah kecamatan di dalam kabupaten/kota tersebut | 18 |

Kolom Kabupaten_Kota dan Tahun digunakan sebagai identitas observasi. Sementara itu, kolom jumlah fasilitas kesehatan, tenaga kesehatan, jumlah penduduk, luas wilayah, dan jumlah kecamatan digunakan sebagai komponen pembentukan indikator pada tahap feature engineering.

Dalam pembentukan fitur rumah sakit, penelitian menggunakan jumlah rumah sakit umum (Jumlah_Rumah_Sakit_Umum). Data rumah sakit khusus tidak digabungkan ke dalam variabel tersebut agar definisi variabel yang digunakan tetap konsisten dengan keputusan pengolahan data.

## 4.3 Kondisi Data

Berdasarkan hasil pemeriksaan dataset utama terintegrasi yang mencakup 304 observasi dari 38 kabupaten/kota di Provinsi Jawa Timur selama periode 2018–2025, ditemukan beberapa kondisi dan karakteristik data yang perlu diperhatikan sebelum dilakukan proses pemodelan.

**Missing Values:**

Pemeriksaan *missing values* dilakukan untuk mengetahui kelengkapan nilai pada setiap variabel yang digunakan dalam dataset utama. Pemeriksaan ini penting karena nilai yang tidak tersedia dapat memengaruhi proses perhitungan fitur rasio dan kepadatan pada tahap *feature engineering*.

Dalam dataset utama terbaru, variabel yang digunakan telah disesuaikan dengan rancangan penelitian, yaitu jumlah rumah sakit umum, Puskesmas, Posyandu, tempat tidur rumah sakit, dokter, perawat, bidan, jumlah penduduk, luas wilayah, dan jumlah kecamatan. Data klinik serta rincian Puskesmas rawat inap dan non-rawat inap tidak digunakan dalam dataset final.

Nilai yang tidak tersedia perlu dibedakan dari nilai nol. Nilai nol menunjukkan tidak adanya jumlah atau fasilitas pada variabel tertentu, sedangkan *missing value* menunjukkan informasi yang tidak tersedia pada sumber data. Oleh karena itu, penanganan nilai kosong dilakukan dengan memperhatikan keterangan dan karakteristik data sumber agar tidak menghasilkan interpretasi yang keliru.

**Duplicate Data:**

Berdasarkan pemeriksaan kombinasi kolom `Kabupaten_Kota` dan `Tahun`, tidak ditemukan data duplikat pada dataset utama. Dataset terdiri atas 304 baris yang mencakup 38 kabupaten/kota selama delapan tahun pengamatan, yaitu 2018–2025.

Pemeriksaan ini dilakukan untuk memastikan bahwa setiap kabupaten/kota hanya memiliki satu observasi pada setiap tahun pengamatan sehingga proses integrasi dan analisis antarperiode dapat dilakukan secara konsisten.

**Outliers:**

Data fasilitas kesehatan dan tenaga kesehatan memiliki variasi nilai antarwilayah maupun antarperiode. Perbedaan jumlah penduduk, luas wilayah, serta konsentrasi fasilitas kesehatan dapat menyebabkan beberapa wilayah memiliki nilai indikator yang jauh lebih tinggi atau lebih rendah dibandingkan wilayah lainnya.

Kondisi tersebut perlu diperiksa untuk mengetahui apakah nilai ekstrem merupakan karakteristik aktual suatu wilayah atau disebabkan oleh ketidakkonsistenan pencatatan dan pengolahan data. Pemeriksaan outlier dapat dilakukan menggunakan metode statistik seperti *Interquartile Range* (IQR), serta didukung pemeriksaan perubahan nilai antarperiode.

Nilai ekstrem tidak secara otomatis dihapus karena dapat merepresentasikan kondisi sebenarnya. Penanganannya perlu mempertimbangkan hasil pemeriksaan terhadap data sumber dan pengaruhnya terhadap proses clustering.

**Imbalanced Data:**

Ketidakseimbangan kelas tidak menjadi permasalahan utama pada tahap *Data Understanding* karena penelitian menggunakan pendekatan *Unsupervised Learning* dengan metode clustering. Pada tahap ini belum terdapat label kelas awal yang menunjukkan kelompok mayoritas maupun minoritas.

Distribusi jumlah anggota setiap klaster baru dapat diketahui setelah algoritma clustering dijalankan. Oleh karena itu, proporsi anggota klaster akan dianalisis pada tahap evaluasi dan *cluster profiling*, bukan ditangani menggunakan teknik penyeimbangan kelas seperti pada permasalahan klasifikasi.

**Noise:**

Potensi *noise* pada dataset dapat berasal dari perbedaan struktur, format, dan penyajian data pada publikasi setiap tahun. Selain itu, perubahan nilai fasilitas kesehatan dan tenaga kesehatan antarperiode perlu diperhatikan karena dapat memengaruhi pola yang dipelajari oleh algoritma clustering.

Untuk mengurangi pengaruh kesalahan pencatatan dan ketidakkonsistenan data, dilakukan penyesuaian format nilai numerik, normalisasi nama wilayah, penyeragaman satuan, serta pemeriksaan nilai yang tidak tersedia. Nilai yang menunjukkan perubahan cukup besar tetap perlu diperiksa berdasarkan sumber data sebelum ditetapkan sebagai kesalahan atau *noise*.

**Data Quality Issues:**

Beberapa aspek kualitas data yang perlu diperhatikan dalam penelitian ini meliputi:

1. Perbedaan struktur kolom dan format penyajian data pada setiap tahun publikasi.
2. Perbedaan format penulisan nama kabupaten/kota pada sumber data yang berbeda.
3. Perbedaan satuan jumlah penduduk sehingga diperlukan penyeragaman ke dalam satuan jiwa sebelum digunakan dalam perhitungan.
4. Adanya variasi jumlah fasilitas kesehatan dan tenaga kesehatan antarwilayah maupun antarperiode.

Secara keseluruhan, kondisi data tersebut menjadi pertimbangan dalam pelaksanaan tahap *Data Preparation*. Proses pembersihan, pemeriksaan kelengkapan, pembentukan fitur, analisis korelasi, dan standardisasi dilakukan untuk menghasilkan dataset yang lebih konsisten sebelum digunakan dalam pemodelan clustering.


### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.
**Contoh jenis visualisasi yang dapat digunakan:**
- Histogram (distribusi data)
- Boxplot (deteksi outliers)
- Heatmap korelasi (hubungan antar fitur)
- Bar plot (distribusi kategori)
- Scatter plot (hubungan 2 variabel)
- Wordcloud (untuk text data)
- Sample images (untuk image data)
- Time series plot (untuk temporal data)
- Confusion matrix heatmap
- Class distribution plot


#### Visualisasi 1: [Judul Visualisasi]
[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

#### Visualisasi 2: [Judul Visualisasi]

[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

#### Visualisasi 3: [Judul Visualisasi]

[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

---

## 5. DATA PREPARATION

### 5.1 Data Cleaning

Proses data cleaning dilakukan untuk memastikan setiap dataset memiliki struktur, format, dan nilai yang konsisten sebelum digabungkan menjadi dataset utama. Tahapan ini meliputi beberapa proses berikut.

**1. Penyesuaian Struktur Data**

Setiap dataset yang diperoleh dari berbagai sumber memiliki struktur kolom dan format penyajian yang berbeda. Oleh karena itu, dilakukan penyesuaian nama kolom agar memiliki format yang seragam. Penyesuaian ini bertujuan mempermudah proses pengolahan serta penggabungan data berdasarkan variabel yang sesuai.

**2. Normalisasi Nama Wilayah**

Nama kabupaten/kota diseragamkan untuk memastikan data dari berbagai sumber dapat digabungkan berdasarkan identitas wilayah yang sama. Penyesuaian dilakukan terhadap variasi penulisan nama wilayah, seperti penggunaan istilah Kabupaten, Kab., Kab, dan Kota. Dengan demikian, setiap wilayah memiliki penamaan yang konsisten pada seluruh dataset.

**3. Penghapusan Baris yang Tidak Diperlukan**

Baris yang berisi jumlah keseluruhan Provinsi Jawa Timur, judul tabel, keterangan, catatan sumber, maupun baris kosong tidak dimasukkan ke dalam dataset. Proses ini dilakukan agar data yang digunakan hanya mencakup 38 kabupaten/kota di Provinsi Jawa Timur.

**4. Penyesuaian Format Nilai Numerik**

Nilai pada kolom numerik disesuaikan agar memiliki format yang dapat diolah secara komputasional. Penyesuaian dilakukan terhadap nilai yang menggunakan tanda pemisah ribuan, spasi, maupun karakter khusus. Tanda hubung yang berdasarkan keterangan sumber merepresentasikan nilai nol dikonversi menjadi nol, sedangkan nilai yang menunjukkan data tidak tersedia tetap diperlakukan sebagai missing value.

**5. Penyesuaian Satuan Jumlah Penduduk**

Data jumlah penduduk tahun 2018–2024 disajikan dalam satuan ribuan jiwa sehingga dikalikan dengan 1.000 untuk memperoleh satuan jiwa. Sementara itu, data tahun 2025 telah menggunakan satuan jiwa sehingga tidak memerlukan konversi tambahan. Penyesuaian ini dilakukan agar seluruh data jumlah penduduk memiliki satuan yang konsisten.

**6. Penyesuaian Variabel Jumlah Rumah Sakit**

Variabel jumlah rumah sakit pada dataset utama menggunakan data jumlah rumah sakit umum (RSU). Oleh karena itu, data rumah sakit umum disiapkan sebagai variabel `Jumlah_Rumah_Sakit_Umum` tanpa menjumlahkannya dengan jumlah rumah sakit khusus (RSK). Penyesuaian ini dilakukan agar variabel yang digunakan tetap sesuai dengan cakupan dataset akhir yang telah ditetapkan.

**7. Penanganan Missing Values**

Pemeriksaan missing values dilakukan untuk mengidentifikasi nilai yang tidak tersedia pada setiap variabel. Nilai yang tidak tersedia dibedakan dari nilai nol karena keduanya memiliki makna yang berbeda. Penanganan dilakukan dengan mempertimbangkan karakteristik variabel dan ketersediaan informasi dari sumber data. Variabel jumlah klinik dan pemisahan jumlah Puskesmas rawat inap maupun non-rawat inap tidak dimasukkan dalam dataset utama akhir.

**8. Pemeriksaan Duplikasi**

Pemeriksaan duplikasi dilakukan berdasarkan kombinasi atribut `Kabupaten_Kota` dan `Tahun`. Kombinasi kedua atribut tersebut digunakan sebagai identitas unik setiap observasi karena satu wilayah dapat memiliki beberapa catatan untuk tahun yang berbeda. Pemeriksaan ini bertujuan memastikan tidak terdapat pencatatan ganda pada wilayah dan tahun yang sama.

Setelah tahapan data cleaning dilakukan, data dari berbagai sumber disiapkan untuk proses integrasi. Dataset utama yang digunakan dalam penelitian terdiri atas **304 baris dan 12 kolom**, yang mencakup 38 kabupaten/kota di Provinsi Jawa Timur selama periode 2018–2025. Dataset tersebut selanjutnya digunakan sebagai dasar untuk tahapan feature engineering dan preprocessing.

### 5.2 Feature Engineering

Feature engineering dilakukan untuk membentuk variabel baru yang dapat merepresentasikan tingkat ketersediaan fasilitas dan tenaga kesehatan secara proporsional pada setiap kabupaten/kota di Provinsi Jawa Timur. Proses ini mengolah variabel dasar dari dataset utama menjadi indikator rasio dan kepadatan dengan mempertimbangkan jumlah penduduk, jumlah kecamatan, serta luas wilayah agar perbandingan antarwilayah tidak bias oleh ukuran populasi maupun luas geografis.

#### 5.2.1 Creating New Features

Pembentukan fitur baru dilakukan dengan menghitung sembilan indikator rasio dan kepadatan sebagai kandidat fitur pemodelan. Penetapan rumus dan skala pengali pada fitur-fitur tersebut didasarkan pada empat rujukan utama berikut:

1. **Peraturan Menteri Kesehatan (Permenkes) RI Nomor 19 Tahun 2024 tentang Penyelenggaraan Pusat Kesehatan Masyarakat (Pasal 10):** Menetapkan kewajiban minimal satu Puskesmas di setiap kecamatan serta rasio penduduk terhadap Puskesmas sebesar 1:30.000. Ketentuan ini menjadi dasar langsung pembentukan `rasio_puskesmas_per_kecamatan` dan `rasio_puskesmas_per_30rb_penduduk`.
2. **Profil Kesehatan Indonesia dan Pedoman Perencanaan Kebutuhan SDM Kesehatan (Kemenkes RI):** Menggunakan satuan indikator per 1.000 penduduk untuk mengukur ketersediaan tenaga medis dan keperawatan secara relatif terhadap populasi. Acuan ini digunakan pada `rasio_dokter_per_1000_penduduk`, `rasio_perawat_per_1000_penduduk`, dan `rasio_bidan_per_1000_penduduk`.
3. **Indikator Statistik Kesehatan Global WHO (*Global Health Observatory* — *Hospital Bed Density*):** Menggunakan rasio kapasitas tempat tidur rumah sakit terhadap populasi sebagai indikator ketersediaan layanan rawat inap rujukan (`rasio_tt_per_1000_penduduk`). Skala per 1.000 penduduk dipilih sebagai penyesuaian satuan penyajian agar seragam dengan indikator tenaga kesehatan, tanpa menetapkan ambang minimum baku karena WHO menyatakan tidak ada norma global tunggal yang berlaku untuk semua wilayah.
4. **Normalisasi Beban Populasi dan Kepadatan Spasial (*Spatial Density*):** Karena acuan resmi Kemenkes untuk Posyandu menggunakan basis per desa/kelurahan, skala per 1.000 penduduk digunakan pada `rasio_posyandu_per_1000_penduduk` sebagai indikator normalisasi jangkauan layanan berbasis masyarakat terhadap populasi. Sementara itu, skala per 100 km² digunakan pada `kepadatan_puskesmas_per_100km2` dan `kepadatan_rs_per_100km2` untuk menggambarkan konsentrasi fasilitas terhadap luas wilayah dalam angka yang mudah diinterpretasikan.

Rincian sembilan fitur kandidat yang dibentuk disajikan pada tabel berikut.

| No. | Nama Fitur | Rumus Perhitungan | Dasar dan Tujuan |
|---|---|---|---|
| 1 | `rasio_tt_per_1000_penduduk` | (Jumlah tempat tidur RS / Jumlah penduduk) × 1.000 | Menggambarkan kapasitas tempat tidur rumah sakit relatif terhadap populasi berdasarkan indikator *Hospital Bed Density* WHO yang disesuaikan ke skala per 1.000 penduduk. |
| 2 | `rasio_dokter_per_1000_penduduk` | (Jumlah dokter / Jumlah penduduk) × 1.000 | Menggambarkan ketersediaan dokter per 1.000 penduduk mengacu pada satuan indikator Profil Kesehatan Indonesia dan SDM Kesehatan Kemenkes RI. |
| 3 | `rasio_perawat_per_1000_penduduk` | (Jumlah perawat / Jumlah penduduk) × 1.000 | Menggambarkan ketersediaan tenaga perawat per 1.000 penduduk mengacu pada satuan indikator SDM Kesehatan Kemenkes RI. |
| 4 | `rasio_bidan_per_1000_penduduk` | (Jumlah bidan / Jumlah penduduk) × 1.000 | Menggambarkan ketersediaan tenaga bidan per 1.000 penduduk mengacu pada satuan indikator SDM Kesehatan Kemenkes RI. |
| 5 | `rasio_puskesmas_per_kecamatan` | Jumlah Puskesmas / Jumlah kecamatan | Menggambarkan pemerataan Puskesmas secara administratif berdasarkan ketentuan minimal satu Puskesmas per kecamatan pada Permenkes No. 19 Tahun 2024 Pasal 10. |
| 6 | `rasio_puskesmas_per_30rb_penduduk` | (Jumlah Puskesmas / Jumlah penduduk) × 30.000 | Menggambarkan kecukupan Puskesmas terhadap beban populasi berdasarkan rasio 1:30.000 penduduk pada Permenkes No. 19 Tahun 2024 Pasal 10. |
| 7 | `rasio_posyandu_per_1000_penduduk` | (Jumlah Posyandu / Jumlah penduduk) × 1.000 | Menggambarkan jangkauan layanan Posyandu relatif terhadap populasi menggunakan normalisasi per 1.000 penduduk. |
| 8 | `kepadatan_puskesmas_per_100km2` | (Jumlah Puskesmas / Luas wilayah) × 100 | Menggambarkan konsentrasi spasial Puskesmas per 100 km² untuk mempertimbangkan perbedaan luas wilayah antar kabupaten/kota. |
| 9 | `kepadatan_rs_per_100km2` | (Jumlah total rumah sakit / Luas wilayah) × 100 | Menggambarkan konsentrasi spasial total rumah sakit (gabungan RSU dan RS Khusus) per 100 km² luas wilayah. |

Catatan metodologis:
- Fitur 1–6 memiliki dasar berupa indikator atau regulasi nasional/global, dengan memperhatikan perbedaan definisi, satuan, dan periode berlakunya acuan.
- Fitur 7–9 merupakan indikator analitis yang dirancang untuk kebutuhan perbandingan antarwilayah. Ketiganya tidak diklaim sebagai ambang batas kecukupan resmi pemerintah maupun WHO.
- Penggunaan basis 1.000 penduduk dan 100 km² bertujuan menormalisasi perbedaan ukuran populasi dan luas wilayah agar indikator lebih mudah dibandingkan.
- Nilai rasio dan kepadatan menggambarkan ketersediaan relatif, bukan secara langsung mutu pelayanan, distribusi fasilitas pada tingkat desa, atau waktu tempuh masyarakat menuju fasilitas kesehatan.

#### 5.2.2 Feature Extraction

Feature extraction dilakukan dengan memperoleh informasi baru dari variabel-variabel yang telah tersedia dalam dataset utama. Pada penelitian ini, proses tersebut dilakukan melalui pembentukan rasio dan kepadatan dari jumlah fasilitas kesehatan, jumlah tenaga kesehatan, jumlah penduduk, luas wilayah, dan jumlah kecamatan.

Sembilan fitur yang dihasilkan mewakili beberapa dimensi ketersediaan layanan kesehatan, yaitu:

1. **Ketersediaan kapasitas pelayanan rumah sakit**, yang direpresentasikan oleh rasio tempat tidur rumah sakit per 1.000 penduduk.
2. **Ketersediaan tenaga kesehatan**, yang direpresentasikan oleh rasio dokter, perawat, dan bidan per 1.000 penduduk.
3. **Ketersediaan fasilitas pelayanan kesehatan tingkat pertama**, yang direpresentasikan oleh rasio Puskesmas per kecamatan dan per 30.000 penduduk.
4. **Ketersediaan upaya kesehatan berbasis masyarakat**, yang direpresentasikan oleh rasio Posyandu per 1.000 penduduk.
5. **Konsentrasi fasilitas berdasarkan luas geografis**, yang direpresentasikan oleh kepadatan Puskesmas dan rumah sakit umum per 100 km².

Melalui proses tersebut, data jumlah absolut diubah menjadi indikator relatif yang dapat digunakan untuk membandingkan karakteristik ketersediaan layanan kesehatan antarwilayah. Fitur `Kabupaten_Kota` dan `Tahun` tetap dipertahankan sebagai metadata untuk identifikasi observasi, tetapi tidak dimasukkan sebagai variabel numerik dalam perhitungan clustering.

Pada tahap ini tidak dilakukan ekstraksi fitur menggunakan metode Principal Component Analysis (PCA) maupun pembentukan indeks komposit. Seluruh sembilan indikator tetap dipertahankan dalam bentuk fitur individual agar masing-masing aspek ketersediaan layanan kesehatan masih dapat diinterpretasikan.

#### 5.2.3 Feature Selection

Seleksi fitur dilakukan untuk menilai hubungan antarindikator dan mengidentifikasi kemungkinan redundansi sebelum digunakan dalam tahap pemodelan clustering. Analisis korelasi menggunakan metode Pearson dan Spearman yang dihitung hanya pada data training. Pembatasan tersebut dilakukan untuk menghindari penggunaan informasi dari validation dan test set dalam proses pemeriksaan serta pengambilan keputusan fitur.

Pearson digunakan untuk mengukur hubungan linear antarfitur, sedangkan Spearman digunakan untuk mengukur hubungan monotonik berdasarkan peringkat. Pasangan fitur dengan nilai korelasi absolut sebesar atau lebih dari 0,90 ditandai untuk pemeriksaan lebih lanjut. Ambang tersebut digunakan sebagai penanda diagnostik, bukan sebagai aturan otomatis untuk menghapus fitur.

Hasil analisis pada training set menunjukkan tiga pasangan fitur dengan korelasi Pearson absolut sebesar atau lebih dari 0,90.

| Pasangan Fitur | Korelasi Pearson | Korelasi Spearman |
|---|---:|---:|
| `rasio_tt_per_1000_penduduk` dan `rasio_perawat_per_1000_penduduk` | 0,958 | 0,790 |
| `rasio_tt_per_1000_penduduk` dan `kepadatan_rs_per_100km2` | 0,943 | 0,844 |
| `rasio_perawat_per_1000_penduduk` dan `kepadatan_rs_per_100km2` | 0,944 | 0,681 |

Hasil tersebut menunjukkan adanya hubungan linear yang kuat pada beberapa pasangan fitur. Namun, nilai korelasi Pearson yang tinggi tidak secara otomatis menunjukkan bahwa kedua fitur memiliki makna yang sepenuhnya sama. Perbedaan nilai korelasi Spearman juga menunjukkan bahwa pola hubungan berdasarkan peringkat tidak selalu sekuat hubungan linearnya.

Berdasarkan hasil pemeriksaan korelasi dan pertimbangan substantif terhadap masing-masing indikator, seluruh sembilan fitur tetap dipertahankan sebagai fitur awal clustering. Keputusan tersebut diambil karena setiap fitur merepresentasikan aspek yang relevan, baik dari sisi jumlah tenaga kesehatan, kapasitas fasilitas, ketersediaan pelayanan tingkat pertama, maupun konsentrasi geografis fasilitas kesehatan.

Dengan demikian, tidak dilakukan penghapusan fitur secara otomatis hanya berdasarkan nilai korelasi. Potensi redundansi antarfitur tetap menjadi perhatian dan akan dipertimbangkan kembali dalam tahap pemodelan serta evaluasi clustering.

**Ringkasan hasil feature engineering:**
Berdasarkan proses pembentukan fitur, ekstraksi informasi, dan seleksi fitur, diperoleh dataset dengan 304 observasi dan 11 kolom, yang terdiri atas dua kolom metadata (`Kabupaten_Kota` dan `Tahun`) serta sembilan fitur rasio dan kepadatan. Seluruh fitur telah diperiksa untuk memastikan tidak terdapat nilai kosong maupun nilai tak hingga, serta seluruh denominator yang digunakan memiliki nilai positif.

Kesembilan fitur ditetapkan sebagai fitur awal untuk proses clustering. Analisis distribusi, pemeriksaan kandidat outlier, korelasi, dan standardisasi dilanjutkan pada tahap data preparation berikutnya.

### 5.3 Data Transformation

Data transformation dilakukan untuk menyiapkan fitur hasil feature engineering agar memiliki skala yang sesuai sebelum digunakan dalam proses pemodelan clustering. Pada penelitian ini, transformasi data tabular dilakukan melalui standardisasi menggunakan metode `StandardScaler`. Selain itu, dilakukan pemeriksaan kebutuhan encoding terhadap variabel kategorikal serta penentuan penggunaan transformasi tambahan berdasarkan karakteristik distribusi fitur.

#### 5.3.1 Encoding

Encoding merupakan proses mengubah data kategorikal menjadi representasi numerik agar dapat digunakan oleh algoritma machine learning. Namun, pada penelitian ini tidak dilakukan proses encoding karena seluruh sembilan fitur yang digunakan sebagai variabel masukan clustering telah berbentuk numerik, yaitu fitur rasio dan kepadatan hasil feature engineering.

Kolom `Kabupaten_Kota` dan `Tahun` tetap dipertahankan sebagai metadata untuk mengidentifikasi wilayah dan periode pengamatan. Kedua kolom tersebut tidak digunakan sebagai variabel masukan dalam perhitungan clustering. `Kabupaten_Kota` merupakan identitas wilayah, sedangkan `Tahun` menunjukkan periode pengamatan. Mengubah kedua kolom tersebut menjadi angka melalui encoding tidak diperlukan karena dapat memberikan representasi numerik yang tidak mencerminkan besaran atau jarak substantif antarwilayah maupun antarperiode.

Dengan demikian, proses encoding seperti Label Encoding, One-Hot Encoding, dan Ordinal Encoding tidak diterapkan. Keputusan ini diambil karena variabel yang digunakan dalam pemodelan sudah memiliki representasi numerik yang sesuai dengan tujuan analisis.

#### 5.3.2 Scaling (Standardization)

Standardisasi dilakukan untuk menyamakan skala pengukuran seluruh fitur sebelum digunakan dalam pemodelan clustering. Meskipun sembilan fitur telah berbentuk rasio dan kepadatan, masing-masing masih memiliki rentang nilai dan variasi yang berbeda. Perbedaan skala tersebut dapat menyebabkan fitur dengan rentang atau variasi nilai lebih besar memberikan pengaruh yang lebih dominan dalam perhitungan jarak.

Untuk mengatasi permasalahan tersebut, penelitian ini menggunakan metode `StandardScaler` dari pustaka Scikit-learn. Metode ini melakukan standardisasi dengan mengurangi nilai setiap fitur menggunakan rata-rata fitur, kemudian membaginya dengan standar deviasi fitur yang bersangkutan.

Standardisasi dilakukan menggunakan persamaan berikut:

$$
z = \frac{x-\mu}{\sigma}
$$

Keterangan:

- $z$ = nilai fitur setelah standardisasi.
- $x$ = nilai fitur sebelum standardisasi.
- $\mu$ = nilai rata-rata (*mean*) fitur pada data training.
- $\sigma$ = standar deviasi (*standard deviation*) fitur pada data training.

Melalui proses tersebut, fitur pada data training memiliki rata-rata mendekati 0 dan standar deviasi populasi mendekati 1. Standardisasi ini bertujuan agar setiap fitur memiliki skala yang lebih sebanding sehingga tidak terjadi dominasi hanya karena perbedaan satuan atau rentang nilai.

Pemilihan `StandardScaler` juga mempertimbangkan karakteristik algoritma clustering yang direncanakan. Algoritma berbasis jarak seperti K-Means sensitif terhadap perbedaan skala antarfitur. Oleh karena itu, standardisasi diperlukan agar perhitungan jarak dapat mempertimbangkan seluruh fitur secara lebih seimbang.

**Implementasi standardisasi:**

Standardisasi dilakukan setelah data dibagi menjadi training, validation, dan test set. Objek `StandardScaler` hanya di-fit menggunakan data training untuk memperoleh nilai rata-rata dan standar deviasi masing-masing fitur. Parameter yang diperoleh kemudian digunakan untuk mentransformasikan validation dan test set.

Tahapan implementasi yang dilakukan adalah:

1. Membuat objek `StandardScaler`.
2. Melakukan `fit_transform()` pada data training untuk menghitung parameter standardisasi sekaligus mentransformasikan fitur training.
3. Melakukan `transform()` pada validation set menggunakan parameter yang diperoleh dari training set.
4. Melakukan `transform()` pada test set menggunakan parameter training yang sama.
5. Memeriksa hasil standardisasi untuk memastikan tidak terdapat nilai kosong maupun nilai tak hingga.

Strategi tersebut diterapkan untuk mencegah data leakage, yaitu masuknya informasi dari validation atau test set ke dalam proses pembelajaran parameter preprocessing. Dengan demikian, informasi dari kedua subset tersebut tidak digunakan untuk menghitung rata-rata maupun standar deviasi scaler.

**Hasil standardisasi:**

Berdasarkan proses pembagian data pada tahap sebelumnya, standardisasi diterapkan pada sembilan fitur dengan hasil sebagai berikut.

| Subset Data | Jumlah Observasi | Jumlah Fitur | Dimensi Setelah Standardisasi |
|---|---:|---:|---|
| Training | 208 | 9 | 208 × 9 |
| Validation | 48 | 9 | 48 × 9 |
| Test | 48 | 9 | 48 × 9 |
| **Total** | **304** | **9** | **304 × 9** |

Hasil pemeriksaan menunjukkan bahwa seluruh matriks hasil standardisasi memiliki jumlah fitur yang sesuai, tidak mengandung nilai kosong, dan seluruh nilainya bersifat finite. Pemeriksaan statistik pada data training juga dilakukan untuk memastikan rata-rata hasil standardisasi mendekati 0 dan standar deviasi populasi mendekati 1.

Selain itu, seluruh 304 observasi juga ditransformasikan menggunakan objek scaler yang sebelumnya hanya di-fit pada data training. Proses ini dilakukan untuk menghasilkan dataset fitur terstandardisasi secara lengkap tanpa menghitung ulang parameter scaler menggunakan seluruh observasi.

**Keputusan transformasi tambahan:**

Selain standardisasi, notebook menyediakan opsi transformasi `log1p` untuk menangani kemungkinan distribusi fitur yang menceng ke kanan. Namun, transformasi tersebut tidak diterapkan pada konfigurasi yang digunakan karena ditetapkan bahwa analisis distribusi dan skewness terlebih dahulu menjadi dasar pertimbangan transformasi. Pada implementasi saat ini, nilai `GUNAKAN_LOG1P` ditetapkan menjadi `False`, sehingga seluruh fitur tetap menggunakan nilai asli sebelum proses standardisasi.

Dengan demikian, transformasi yang diterapkan pada penelitian ini hanya berupa standardisasi menggunakan `StandardScaler`, tanpa encoding dan tanpa transformasi logaritmik.

#### 5.3.3 Ringkasan Data Transformation

Berdasarkan proses transformasi data, dapat disimpulkan bahwa sembilan fitur numerik hasil feature engineering telah distandardisasi menggunakan `StandardScaler`. Proses encoding tidak dilakukan karena seluruh fitur masukan clustering telah berbentuk numerik, sedangkan kolom identitas wilayah dan tahun hanya digunakan sebagai metadata.

Standardisasi dilakukan dengan menggunakan parameter yang diperoleh dari training set dan diterapkan secara konsisten pada validation set, test set, serta seluruh dataset. Pendekatan tersebut bertujuan menyamakan skala fitur sekaligus menghindari data leakage. Hasil akhirnya berupa matriks fitur terstandardisasi yang siap digunakan pada tahap pemodelan clustering.


### 5.4 Data Splitting

Data splitting dilakukan untuk membagi dataset menjadi tiga subset, yaitu training set, validation set, dan test set. Pembagian data bertujuan untuk menyediakan data yang digunakan dalam pengembangan model, pemilihan model, serta evaluasi akhir terhadap kemampuan generalisasi model pada data yang belum digunakan selama proses pengembangan.

Dataset penelitian terdiri atas 304 observasi yang mencakup 38 kabupaten/kota di Provinsi Jawa Timur selama periode 2018–2025. Setiap kabupaten/kota memiliki delapan observasi tahunan. Karena observasi dari wilayah yang sama memiliki keterkaitan berdasarkan identitas wilayah dan periode pengamatan, pembagian data tidak dilakukan secara acak berdasarkan baris, melainkan menggunakan pendekatan **Group-based Data Splitting** dengan kabupaten/kota sebagai kelompok (*group*).

#### 5.4.1 Strategi Pembagian Data

Penelitian ini menggunakan metode `GroupShuffleSplit` dari pustaka Scikit-learn. Metode tersebut memungkinkan pembagian data berdasarkan kelompok sehingga seluruh observasi yang berasal dari satu kelompok ditempatkan pada subset yang sama.

Variabel `Kabupaten_Kota` digunakan sebagai identitas kelompok (*group*), sedangkan sembilan fitur hasil feature engineering digunakan sebagai variabel masukan clustering. Dengan pendekatan tersebut, seluruh data tahunan dari satu kabupaten/kota tetap berada dalam satu subset dan tidak tersebar ke subset lainnya.

Pembagian dilakukan dalam dua tahap:

1. **Pemisahan Test Set**

   Sebanyak enam kabupaten/kota dipisahkan terlebih dahulu sebagai test set. Pemisahan ini dilakukan menggunakan `GroupShuffleSplit` dengan `test_size=6` dan `random_state=42`.

2. **Pemisahan Training dan Validation Set**

   Dari 32 kabupaten/kota yang tersisa, enam kabupaten/kota dipisahkan sebagai validation set. Sebanyak 26 kabupaten/kota lainnya digunakan sebagai training set. Proses ini juga menggunakan `GroupShuffleSplit` dengan `test_size=6` dan `random_state=42`.

Parameter `random_state=42` digunakan untuk memastikan pembagian kelompok dapat direproduksi ketika proses dijalankan kembali dengan data dan konfigurasi yang sama.

#### 5.4.2 Hasil Pembagian Data

Berdasarkan proses pembagian tersebut, diperoleh hasil sebagai berikut.

| Subset Data | Jumlah Wilayah | Persentase Wilayah | Jumlah Observasi | Persentase Observasi |
|---|---:|---:|---:|---:|
| Training | 26 | 68,42% | 208 | 68,42% |
| Validation | 6 | 15,79% | 48 | 15,79% |
| Test | 6 | 15,79% | 48 | 15,79% |
| **Total** | **38** | **100%** | **304** | **100%** |

Setiap kabupaten/kota menyumbangkan delapan observasi tahunan secara utuh ke dalam salah satu subset. Dengan demikian, training set terdiri atas 26 wilayah atau 208 observasi, validation set terdiri atas enam wilayah atau 48 observasi, sedangkan test set terdiri atas enam wilayah atau 48 observasi.

Persentase pada tabel dihitung berdasarkan jumlah wilayah maupun jumlah observasi terhadap keseluruhan dataset. Karena setiap wilayah memiliki delapan observasi tahunan, persentase pembagian wilayah dan observasi menghasilkan proporsi yang sama.

#### 5.4.3 Alasan Pemilihan Strategi Group-based Splitting

Pemilihan Group-based Data Splitting didasarkan pada struktur dataset yang berbentuk data panel, yaitu pengamatan terhadap unit wilayah yang sama selama beberapa periode waktu.

Apabila pembagian dilakukan secara acak berdasarkan baris, observasi dari kabupaten/kota yang sama dapat masuk ke training dan test set secara bersamaan. Kondisi tersebut berpotensi menyebabkan informasi karakteristik wilayah yang sama muncul pada data pelatihan maupun data pengujian.

Untuk menghindari kondisi tersebut, seluruh observasi dari satu kabupaten/kota ditempatkan hanya pada satu subset. Strategi ini memiliki beberapa tujuan:

1. **Mencegah kebocoran identitas wilayah:** seluruh observasi dari kabupaten/kota yang sama tidak tersebar ke subset yang berbeda.
2. **Mempertahankan kelengkapan data temporal:** delapan tahun pengamatan dari setiap kabupaten/kota tetap berada dalam subset yang sama.
3. **Menguji kemampuan generalisasi antarwilayah:** model dikembangkan menggunakan wilayah pada training set dan dievaluasi menggunakan wilayah berbeda pada validation serta test set.
4. **Menjaga independensi kelompok antar-subset:** tidak terdapat kabupaten/kota yang sama pada training, validation, dan test set.

Dengan strategi tersebut, skenario evaluasi yang digunakan dalam penelitian ini berfokus pada kemampuan model mengenali pola pengelompokan pada kabupaten/kota yang tidak disertakan dalam proses pengembangan model, bukan untuk memprediksi periode tahun berikutnya.

#### 5.4.4 Penggunaan Training, Validation, dan Test Set

Masing-masing subset memiliki fungsi yang berbeda dalam tahapan pengembangan model.

- **Training Set:** digunakan sebagai data utama dalam proses pengembangan model dan pembelajaran pola clustering. Data ini juga digunakan untuk menghitung parameter standardisasi menggunakan `StandardScaler`.
- **Validation Set:** digunakan selama pengembangan model untuk membandingkan konfigurasi, mengevaluasi hasil sementara, dan membantu menentukan konfigurasi model yang akan dipilih.
- **Test Set:** disimpan untuk evaluasi akhir setelah proses pengembangan dan pemilihan model selesai. Data ini tidak digunakan untuk menentukan parameter preprocessing maupun melakukan penyesuaian model selama tahap pengembangan.

Pemisahan fungsi ketiga subset tersebut dilakukan untuk mengurangi risiko evaluasi yang terlalu optimistis akibat penggunaan data yang sama dalam pengembangan dan pengujian model.

Selain itu, standardisasi dilakukan dengan cara melakukan `fit` pada training set, kemudian menggunakan parameter yang sama untuk mentransformasikan validation dan test set. Prosedur tersebut diterapkan untuk mencegah data leakage dari validation maupun test set ke proses preprocessing.

**Ringkasan hasil data splitting:**

Berdasarkan proses Group-based Data Splitting, dataset sebanyak 304 observasi berhasil dibagi menjadi training set sebanyak 208 observasi, validation set sebanyak 48 observasi, dan test set sebanyak 48 observasi. Ketiga subset mencakup 26, 6, dan 6 kabupaten/kota secara berurutan.

Hasil validasi pada notebook menunjukkan bahwa tidak terdapat kabupaten/kota yang tumpang tindih antar-subset dan setiap kabupaten/kota tetap memiliki delapan tahun pengamatan secara lengkap. Dengan demikian, pembagian data berhasil mempertahankan struktur kelompok wilayah dan menghasilkan subset yang digunakan untuk proses pengembangan serta evaluasi model clustering.

### 5.5 Data Balancing (jika diperlukan)
Pada penelitian ini, proses data balancing tidak diterapkan karena pendekatan machine learning yang digunakan adalah unsupervised learning dengan metode clustering. Dataset yang digunakan tidak memiliki label kelas atau variabel target kategorikal yang menunjukkan kelompok tertentu sebelum proses pemodelan dilakukan.

Teknik balancing seperti SMOTE dan Random Undersampling umumnya digunakan untuk menangani ketidakseimbangan distribusi kelas pada permasalahan supervised learning, khususnya klasifikasi. Oleh karena itu, penerapan teknik tersebut tidak relevan dengan karakteristik dataset dan tujuan penelitian ini.

Selain itu, proses balancing sebelum clustering berpotensi mengubah distribusi alami data sehingga dapat memengaruhi struktur dan pola pengelompokan yang dihasilkan oleh algoritma. Dengan demikian, seluruh data yang telah melalui tahapan data cleaning, feature engineering, data transformation, dan data splitting dipertahankan tanpa penerapan teknik data balancing

### 5.6 Ringkasan Data Preparation

Tahap data preparation dilakukan untuk menghasilkan dataset yang bersih, konsisten, dan siap digunakan dalam proses pemodelan clustering. Proses ini mencakup data cleaning, feature engineering, data transformation, data splitting, pemeriksaan distribusi, deteksi kandidat outlier, analisis korelasi, standardisasi, serta penyimpanan hasil preprocessing.

Ringkasan setiap tahapan dijelaskan berdasarkan apa yang dilakukan, alasan pelaksanaan, dan bagaimana implementasinya sebagai berikut.

| Tahapan | Apa yang dilakukan | Mengapa dilakukan | Bagaimana dilakukan |
|---|---|---|---|
| **Data Cleaning** | Membersihkan dan mengintegrasikan empat kelompok dataset, yaitu fasilitas kesehatan, tempat tidur rumah sakit, tenaga kesehatan, dan demografi. | Memastikan data memiliki format, satuan, dan identitas wilayah-tahun yang konsisten sehingga dapat digabungkan tanpa kesalahan. | Melakukan seleksi kolom, normalisasi nama kabupaten/kota, konversi tipe data, penyesuaian satuan jumlah penduduk, penanganan simbol data, validasi duplikasi, serta integrasi berdasarkan kabupaten/kota dan tahun. |
| **Feature Engineering** | Membentuk sembilan fitur baru berupa rasio dan kepadatan fasilitas serta tenaga kesehatan. | Menghasilkan indikator yang lebih representatif untuk membandingkan ketersediaan layanan kesehatan antarwilayah dengan mempertimbangkan perbedaan jumlah penduduk, jumlah kecamatan, dan luas wilayah. | Menghitung rasio tempat tidur rumah sakit, dokter, perawat, bidan, Puskesmas, dan Posyandu terhadap jumlah penduduk, jumlah kecamatan, serta kepadatan fasilitas per 100 km². |
| **Data Splitting** | Membagi 304 observasi menjadi training, validation, dan test set berdasarkan kelompok kabupaten/kota. | Mencegah kebocoran identitas wilayah (*data leakage*) akibat observasi dari kabupaten/kota yang sama tersebar pada beberapa subset. | Menggunakan `GroupShuffleSplit` dengan pembagian 26 wilayah training (208 observasi), 6 wilayah validation (48 observasi), dan 6 wilayah test (48 observasi), serta `random_state=42`. |
| **Analisis Distribusi** | Memeriksa distribusi dan tingkat kemencengan dari sembilan fitur. | Memahami karakteristik distribusi setiap fitur sebelum menentukan apakah diperlukan transformasi tambahan. | Menghitung nilai skewness dan menggunakan histogram serta boxplot pada training set. |
| **Deteksi Outlier** | Mengidentifikasi kandidat nilai ekstrem pada setiap fitur. | Mengetahui keberadaan nilai yang jauh dari distribusi umum tanpa langsung menganggapnya sebagai kesalahan data. | Menggunakan metode Interquartile Range (IQR) pada training set, kemudian memeriksa nilai ekstrem berdasarkan wilayah dan tahun. Kandidat outlier tidak dihapus secara otomatis. |
| **Analisis Korelasi dan Seleksi Fitur** | Menganalisis hubungan antarfitur dan menetapkan sembilan fitur yang digunakan dalam clustering. | Mengidentifikasi kemungkinan redundansi antarfitur sekaligus mempertahankan indikator yang memiliki makna substantif terhadap ketersediaan layanan kesehatan. | Menghitung korelasi Pearson dan Spearman pada training set. Seluruh sembilan fitur tetap dipertahankan karena korelasi tinggi tidak secara otomatis menjadi alasan untuk menghapus fitur. |
| **Data Transformation** | Melakukan standardisasi terhadap sembilan fitur numerik. | Menyamakan skala antarfitur agar variabel dengan rentang nilai besar tidak mendominasi perhitungan jarak dalam algoritma clustering. | Menggunakan `StandardScaler` yang di-fit pada training set. Parameter hasil fitting kemudian digunakan untuk mentransformasikan validation dan test set. Transformasi log1p tidak diterapkan pada konfigurasi akhir. |
| **Data Balancing** | Tidak melakukan proses data balancing. | Dataset menggunakan pendekatan unsupervised learning dan tidak memiliki label kelas awal yang perlu diseimbangkan. | Tidak menerapkan SMOTE, Random Undersampling, maupun teknik balancing lainnya agar distribusi alami data tetap dipertahankan. |
| **Validasi dan Ekspor** | Memeriksa hasil akhir preprocessing dan menyimpan dataset serta artefak yang diperlukan untuk pemodelan. | Memastikan data siap digunakan, konsisten antar-subset, dan proses preprocessing dapat direproduksi pada tahap pemodelan berikutnya. | Memvalidasi jumlah observasi, kesesuaian fitur, ketiadaan missing value dan nilai tak hingga pada hasil standardisasi, serta menyimpan dataset, metadata, hasil diagnostik, dan objek scaler dalam format CSV dan ZIP. |

Berdasarkan seluruh tahapan tersebut, diperoleh dataset utama yang terdiri dari 304 observasi dari 38 kabupaten/kota selama periode 2018–2025. Dari dataset utama yang memiliki 12 kolom, proses feature engineering menghasilkan sembilan fitur numerik yang digunakan sebagai input clustering, sedangkan identitas kabupaten/kota dan tahun dipertahankan sebagai metadata.

Pembagian data menghasilkan 208 observasi untuk training set, 48 observasi untuk validation set, dan 48 observasi untuk test set. Seluruh subset memiliki sembilan fitur yang sama dan tidak memiliki wilayah yang saling tumpang tindih. Standardisasi dilakukan menggunakan parameter yang diperoleh dari training set untuk menghindari data leakage.

Dengan demikian, tahap data preparation menghasilkan dataset yang telah melalui proses pembersihan, integrasi, pembentukan fitur, pemeriksaan karakteristik data, pembagian subset, dan standardisasi. Dataset tersebut selanjutnya digunakan sebagai dasar dalam tahap perancangan dan pengembangan model clustering.

**Catatan:** Tahap data preparation ini belum mencakup pelatihan algoritma clustering, penentuan jumlah cluster, maupun evaluasi hasil pengelompokan. Seluruh proses tersebut dilakukan pada tahap modeling berikutnya.

---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** K-Means Clustering

**Teori Singkat:**

K-Means merupakan salah satu algoritma *unsupervised learning* yang digunakan untuk melakukan pengelompokan data (*clustering*) berdasarkan kemiripan karakteristik antarobservasi. Algoritma ini membagi sejumlah observasi ke dalam sejumlah cluster yang telah ditentukan sebelumnya, dengan setiap cluster direpresentasikan oleh sebuah titik pusat yang disebut *centroid*.

Proses kerja K-Means dilakukan secara iteratif melalui beberapa tahapan. Pertama, algoritma menentukan sejumlah centroid awal berdasarkan jumlah cluster yang ditetapkan. Kedua, setiap observasi ditempatkan ke cluster dengan centroid terdekat berdasarkan jarak Euclidean. Ketiga, posisi centroid diperbarui dengan menghitung rata-rata seluruh observasi yang menjadi anggota masing-masing cluster. Proses tersebut dilakukan secara berulang sampai posisi centroid tidak mengalami perubahan yang berarti atau algoritma mencapai batas iterasi yang ditentukan.

Tujuan utama K-Means adalah meminimalkan variasi di dalam masing-masing cluster (*within-cluster sum of squares* atau WCSS), sehingga observasi yang memiliki karakteristik serupa cenderung berada dalam kelompok yang sama. Fungsi objektif K-Means dapat dinyatakan sebagai berikut:

$$
J = \sum_{i=1}^{n}\sum_{j=1}^{k} r_{ij}
\left\|x_i-\mu_j\right\|_2^2
$$

Keterangan:
- \(J\) = total nilai *within-cluster sum of squares*.
- \(n\) = jumlah seluruh observasi.
- \(k\) = jumlah cluster.
- \(x_i\) = observasi ke-\(i\).
- \(\mu_j\) = centroid cluster ke-\(j\).
- \(r_{ij}\) = indikator keanggotaan observasi ke-\(i\) pada cluster ke-\(j\), bernilai 1 apabila observasi menjadi anggota cluster tersebut dan 0 jika tidak.

Dalam penelitian ini, K-Means digunakan untuk mengelompokkan observasi kabupaten/kota berdasarkan pola ketersediaan fasilitas dan tenaga kesehatan di Provinsi Jawa Timur selama periode 2018–2025.

**Alasan Pemilihan:**

K-Means dipilih sebagai model baseline karena sesuai dengan karakteristik dan tujuan analisis dataset penelitian. Dataset yang digunakan berbentuk tabular dengan sembilan fitur numerik hasil *feature engineering*, yang merepresentasikan rasio dan kepadatan fasilitas serta tenaga kesehatan. Seluruh fitur tersebut telah melalui proses standardisasi menggunakan `StandardScaler` sehingga memiliki skala yang sebanding untuk perhitungan jarak.

Selain itu, penelitian ini menggunakan pendekatan *unsupervised learning* karena tidak memiliki label kelas awal yang menunjukkan kategori ketersediaan fasilitas kesehatan pada setiap observasi. Oleh karena itu, K-Means dapat digunakan untuk menemukan pola pengelompokan secara otomatis berdasarkan kemiripan karakteristik antarwilayah dan tahun pengamatan.

K-Means juga dipilih karena memiliki mekanisme yang relatif sederhana, efisien untuk ukuran dataset penelitian yang terdiri dari 208 observasi training, serta menghasilkan centroid yang dapat digunakan untuk menganalisis karakteristik setiap kelompok. Hal ini memudahkan proses interpretasi hasil clustering berdasarkan sembilan fitur yang digunakan.

Sebagai model baseline, K-Means memberikan pendekatan awal yang dapat dijadikan pembanding bagi model advanced, yaitu Gaussian Mixture Model (GMM). Perbandingan tersebut diperlukan untuk mengetahui apakah pendekatan clustering berbasis centroid dan jarak Euclidean sudah mampu menggambarkan pola data dengan baik atau diperlukan pendekatan probabilistik yang lebih fleksibel.

Meskipun demikian, K-Means memiliki keterbatasan karena cenderung bekerja lebih baik pada cluster yang kompak dan relatif berbentuk bulat. Algoritma ini juga sensitif terhadap inisialisasi centroid dan keberadaan nilai ekstrem. Oleh karena itu, hasil pengelompokan K-Means perlu dievaluasi menggunakan metrik internal clustering dan dibandingkan dengan model lainnya sebelum menentukan pendekatan yang paling sesuai.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

**Model Family / Arsitektur:**

K-Means termasuk dalam keluarga algoritma *partition-based clustering* atau pengelompokan berbasis partisi. Algoritma ini menggunakan pendekatan berbasis centroid (*centroid-based clustering*), yaitu membagi observasi ke dalam sejumlah cluster berdasarkan kedekatan jarak terhadap titik pusat masing-masing cluster.

Pada penelitian ini, K-Means bekerja pada ruang fitur berdimensi sembilan yang terdiri atas rasio dan kepadatan fasilitas serta tenaga kesehatan. Setiap observasi direpresentasikan sebagai sebuah vektor numerik yang kemudian dikelompokkan berdasarkan jarak Euclidean terhadap centroid.

**Hypothesis Space:**

*Hypothesis space* K-Means merupakan himpunan seluruh kemungkinan partisi data menjadi sejumlah cluster tertentu beserta posisi centroid yang dapat dibentuk dalam ruang fitur sembilan dimensi.

Untuk setiap jumlah cluster (\(k\)), model berusaha menemukan konfigurasi centroid dan pembagian keanggotaan observasi yang menghasilkan nilai *within-cluster sum of squares* (WCSS) sekecil mungkin. Setiap observasi ditempatkan pada cluster dengan centroid terdekat sehingga terbentuk batas pengelompokan berdasarkan kedekatan jarak.

Berbeda dengan model *supervised learning*, K-Means tidak mempelajari fungsi untuk memprediksi label target. Model ini mencari struktur kelompok berdasarkan kemiripan karakteristik antarobservasi tanpa membutuhkan label kelas yang telah ditentukan sebelumnya.

Dalam eksperimen ini, ruang kemungkinan pengelompokan dieksplorasi melalui lima kandidat jumlah cluster, yaitu \(k = 2, 3, 4, 5,\) dan \(6\). Setiap kandidat menghasilkan kemungkinan partisi yang berbeda dan dievaluasi menggunakan metrik internal clustering pada training dan validation set.

**Inductive Bias / Asumsi:**

K-Means memiliki beberapa asumsi atau kecenderungan bawaan (*inductive bias*) yang memengaruhi pola pengelompokan yang dihasilkan, yaitu:

1. **Cluster cenderung kompak dan relatif berbentuk bulat atau sferis.** K-Means lebih sesuai untuk mengelompokkan observasi yang memiliki kedekatan terhadap centroid dan penyebaran yang relatif kompak.

2. **Jarak Euclidean merepresentasikan kemiripan antarobservasi.** Observasi dengan jarak Euclidean yang lebih dekat dianggap memiliki karakteristik yang lebih mirip dibandingkan observasi yang jaraknya lebih jauh.

3. **Centroid atau nilai rata-rata dapat mewakili karakteristik cluster.** Setiap kelompok diasumsikan dapat direpresentasikan secara memadai oleh titik pusat yang dihitung dari rata-rata seluruh anggotanya.

4. **Setiap observasi hanya menjadi anggota satu cluster.** K-Means menggunakan pendekatan *hard assignment*, sehingga satu observasi ditempatkan pada satu kelompok tanpa menghasilkan probabilitas keanggotaan terhadap kelompok lainnya.

5. **Cluster memiliki variasi yang relatif sebanding.** Pembagian berdasarkan jarak terhadap centroid cenderung lebih sesuai ketika tingkat penyebaran antarcluster tidak terlalu berbeda.

Selain itu, K-Means sensitif terhadap inisialisasi centroid dan keberadaan nilai ekstrem karena keduanya dapat memengaruhi posisi centroid serta hasil pengelompokan.

**Implikasi terhadap Dataset Penelitian:**

Asumsi K-Means cukup relevan untuk digunakan sebagai model baseline dalam penelitian ini karena dataset memiliki sembilan fitur numerik hasil *feature engineering* yang telah distandardisasi menggunakan `StandardScaler`. Standardisasi membuat setiap fitur berada pada skala yang sebanding sehingga perhitungan jarak Euclidean tidak didominasi oleh fitur yang memiliki rentang nilai lebih besar.

Penggunaan K-Means juga sesuai dengan tujuan penelitian yang ingin menemukan kelompok observasi kabupaten/kota dan tahun berdasarkan kemiripan pola ketersediaan fasilitas serta tenaga kesehatan tanpa menggunakan label kelas awal.

Meskipun demikian, karakteristik data kesehatan antarwilayah belum tentu membentuk kelompok yang benar-benar kompak atau memiliki tingkat penyebaran yang sama. Beberapa fitur juga memiliki korelasi yang relatif tinggi sehingga kemiripan berdasarkan jarak Euclidean perlu diinterpretasikan secara hati-hati.

Oleh karena itu, K-Means digunakan sebagai model baseline untuk mengetahui sejauh mana pendekatan berbasis centroid dapat menggambarkan struktur data penelitian. Keterbatasan asumsi tersebut selanjutnya menjadi pertimbangan dalam membandingkan K-Means dengan Gaussian Mixture Model (GMM) sebagai model advanced.


#### 6.1.3 Implementasi (Ringkas)  **[M]**
```python
# Contoh kode (opsional, bisa dipindah ke GitHub)
from sklearn.cluster import KMeans

# Kandidat jumlah cluster
K_CANDIDATES = [2, 3, 4, 5, 6]

# Konfigurasi awal K-Means
BASELINE_PARAMS = {
    "init": "k-means++",
    "n_init": 10,
    "max_iter": 300,
    "random_state": 42,
    "algorithm": "lloyd"
}

models = {}
labels_train_by_k = {}
labels_val_by_k = {}

# Pelatihan dan assignment cluster
for k in K_CANDIDATES:
    model = KMeans(
        n_clusters=k,
        **BASELINE_PARAMS
    )

    # Model hanya dilatih menggunakan data training
    model.fit(X_train)

    # Assignment cluster
    labels_train = model.predict(X_train)
    labels_val = model.predict(X_val)

    models[k] = model
    labels_train_by_k[k] = labels_train
    labels_val_by_k[k] = labels_val
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:**

Model K-Means menggunakan fungsi objektif *Within-Cluster Sum of Squares* (WCSS), yang juga dikenal sebagai *inertia*. Fungsi ini menghitung jumlah kuadrat jarak antara setiap observasi dengan centroid cluster tempat observasi tersebut ditempatkan.

Secara matematis, fungsi objektif K-Means dirumuskan sebagai berikut:

$$
J = \sum_{i=1}^{n}\sum_{j=1}^{k} r_{ij}\,\lVert x_i-\mu_j\rVert_2^2
$$

Keterangan:
- \(x_i\): observasi ke-i.
- \(\mu_j\): centroid cluster ke-j.
- \(r_{ij}\): bernilai 1 apabila observasi ke-i menjadi anggota cluster ke-j, dan 0 jika tidak.
- \(k\): jumlah cluster.

Tujuan optimasi K-Means adalah meminimalkan nilai WCSS sehingga observasi dalam setiap cluster memiliki jarak yang relatif dekat terhadap centroid-nya. Pada implementasi ini, nilai *inertia* training dicatat untuk setiap kandidat jumlah cluster sebagai salah satu informasi dalam proses analisis.

**Parameter yang digunakan:**

Eksperimen baseline menggunakan konfigurasi parameter K-Means sebagai berikut:

```python
K_CANDIDATES = [2, 3, 4, 5, 6]

BASELINE_PARAMS = {
    "init": "k-means++",
    "n_init": 10,
    "max_iter": 300,
    "random_state": 42,
    "algorithm": "lloyd"
}
```

#### 6.1.5 Hasil Awal  **[O → P]**

**Hasil evaluasi pada validation set:**

Eksperimen baseline K-Means dilakukan dengan menguji lima kandidat jumlah cluster, yaitu \(k = 2, 3, 4, 5,\) dan \(6\). Setiap model dilatih menggunakan 208 observasi training yang terdiri dari 26 kabupaten/kota, kemudian dievaluasi pada 48 observasi validation yang berasal dari 6 kabupaten/kota yang berbeda dari data training.

Evaluasi dilakukan menggunakan tiga metrik internal clustering, yaitu Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index. Hasil pengujian pada validation set ditampilkan pada tabel berikut.

| Jumlah Cluster (k) | Cluster Terbentuk pada Validation | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index |
|---:|---:|---:|---:|---:|
| 2 | 2 | 0.7716 | 0.3865 | 177.1833 |
| 3 | 2 | 0.7716 | 0.3865 | 177.1833 |
| 4 | 2 | 0.7716 | 0.3865 | 177.1833 |
| 5 | 3 | 0.3148 | 0.9014 | 120.5646 |
| 6 | 3 | 0.3581 | 0.8969 | 127.3114 |

Berdasarkan hasil tersebut, kandidat \(k = 2\), \(k = 3\), dan \(k = 4\) menghasilkan nilai ketiga metrik validation yang identik. Ketiganya memperoleh Silhouette Score sebesar 0.7716, Davies-Bouldin Index sebesar 0.3865, dan Calinski-Harabasz Index sebesar 177.1833.

Sementara itu, kandidat \(k = 5\) dan \(k = 6\) menghasilkan nilai Silhouette yang lebih rendah serta nilai Davies-Bouldin yang lebih tinggi dibandingkan tiga kandidat sebelumnya. Nilai Calinski-Harabasz pada kedua kandidat tersebut juga lebih rendah.

**Analisis distribusi anggota cluster:**

Selain membandingkan nilai metrik, pemeriksaan dilakukan terhadap jumlah anggota pada setiap cluster di validation set. Pemeriksaan ini diperlukan untuk mengetahui apakah seluruh cluster yang terbentuk pada training juga memperoleh anggota ketika model diterapkan pada data validation.

Pada kandidat \(k = 2\), distribusi validation terdiri dari:
- Cluster 0: 40 observasi (83,33%).
- Cluster 1: 8 observasi (16,67%).

Pada kandidat \(k = 3\) dan \(k = 4\), meskipun model membentuk tiga dan empat cluster pada data training, hanya dua cluster yang terisi pada validation. Distribusi anggota validation tetap sama, yaitu 40 dan 8 observasi.

Adapun kandidat \(k = 5\) menghasilkan tiga cluster pada validation dengan distribusi:
- Cluster 0: 24 observasi (50%).
- Cluster 1: 8 observasi (16,67%).
- Cluster 2: 16 observasi (33,33%).

Kandidat \(k = 6\) juga menghasilkan tiga cluster pada validation, dengan distribusi:
- Cluster 0: 21 observasi (43,75%).
- Cluster 2: 19 observasi (39,58%).
- Cluster 3: 8 observasi (16,67%).

Hasil tersebut menunjukkan bahwa jumlah cluster yang ditentukan pada saat training tidak selalu sama dengan jumlah cluster yang terisi ketika model diterapkan pada validation. Dengan demikian, penilaian model tidak cukup hanya berdasarkan jumlah cluster yang ditentukan atau nilai metrik, tetapi juga perlu mempertimbangkan keterwakilan anggota cluster pada data validation.

**Penetapan kandidat baseline sementara:**

Berdasarkan hasil evaluasi, \(k = 2\) ditetapkan sebagai kandidat kerja sementara untuk model baseline K-Means. Pemilihan ini didasarkan pada pertimbangan bahwa kandidat \(k = 2\), \(k = 3\), dan \(k = 4\) menghasilkan nilai metrik serta distribusi anggota validation yang identik. Oleh karena itu, \(k = 2\) dipilih karena memiliki struktur yang sama pada validation dengan kompleksitas model yang lebih sederhana.

Namun, pemilihan \(k = 2\) belum merupakan keputusan final mengenai jumlah kelompok substantif dalam penelitian. Kandidat tersebut masih perlu dibandingkan dengan model advanced Gaussian Mixture Model (GMM), serta diperiksa melalui analisis profil cluster dan evaluasi akhir.

Perlu diperhatikan bahwa nomor cluster yang dihasilkan K-Means bersifat arbitrer. Oleh karena itu, cluster 0 dan cluster 1 belum dapat langsung diinterpretasikan sebagai kategori rendah, sedang, atau tinggi. Interpretasi karakteristik masing-masing cluster dilakukan berdasarkan profil fitur pada tahap analisis berikutnya.

**Batasan evaluasi:**

Hasil pada bagian ini merupakan hasil awal berdasarkan validation set. Data test tidak digunakan dalam pelatihan, pemilihan jumlah cluster, maupun proses optimasi baseline. Evaluasi akhir menggunakan test set akan dilakukan pada Bab 7 untuk menilai hasil model pada data yang belum digunakan selama proses pengembangan.

**Visualisasi hasil validation:**

[Gambar Perbandingan Training dan validation]

Gambar ini menampilkan tiga grafik, yaitu Validation Silhouette Score, Validation Davies-Bouldin Index, dan Validation Calinski-Harabasz Index, untuk memperlihatkan perbandingan kualitas clustering pada setiap kandidat jumlah cluster.


---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** Gaussian Mixture Model (GMM)

**Teori Singkat:**

Gaussian Mixture Model (GMM) merupakan algoritma *unsupervised learning* yang digunakan untuk melakukan clustering dengan pendekatan probabilistik. GMM mengasumsikan bahwa data berasal dari gabungan beberapa distribusi Gaussian, di mana setiap distribusi merepresentasikan satu cluster.

Setiap komponen Gaussian memiliki tiga parameter utama, yaitu *mixture weight* (\(\pi_k\)) yang menunjukkan proporsi suatu komponen, *mean* (\(\mu_k\)) yang menunjukkan pusat distribusi, dan *covariance* (\(\Sigma_k\)) yang menggambarkan bentuk serta penyebaran data dalam komponen tersebut.

GMM umumnya menggunakan algoritma *Expectation-Maximization* (EM) untuk mengestimasi parameter model melalui dua tahapan yang dilakukan secara berulang:

1. **Expectation (E-step):** Menghitung probabilitas setiap observasi untuk menjadi anggota masing-masing komponen Gaussian.
2. **Maximization (M-step):** Memperbarui nilai *mixture weight*, *mean*, dan *covariance* berdasarkan probabilitas keanggotaan yang telah dihitung.

Proses tersebut dilakukan secara berulang hingga model mencapai kondisi konvergensi atau batas iterasi yang ditentukan.

Berbeda dengan K-Means yang menetapkan setiap observasi ke satu cluster berdasarkan jarak terdekat (*hard assignment*), GMM menghasilkan probabilitas keanggotaan (*soft assignment*). Dengan demikian, GMM dapat memberikan informasi mengenai tingkat keyakinan model terhadap pengelompokan setiap observasi.

**Alasan Pemilihan:**

GMM dipilih sebagai model *advanced* karena memiliki pendekatan clustering yang lebih fleksibel dibandingkan K-Means. Penelitian ini menggunakan sembilan fitur numerik hasil *feature engineering* yang telah distandardisasi untuk menggambarkan ketersediaan fasilitas dan tenaga kesehatan di kabupaten/kota Provinsi Jawa Timur.

Pola ketersediaan fasilitas dan tenaga kesehatan dapat memiliki kombinasi indikator yang berbeda antarwilayah. Oleh karena itu, pengelompokan tidak selalu harus didasarkan pada jarak terhadap centroid dengan asumsi cluster yang cenderung kompak.

GMM memungkinkan pembentukan cluster berdasarkan distribusi probabilitas serta dapat merepresentasikan kelompok dengan bentuk, orientasi, dan penyebaran yang berbeda melalui pengaturan matriks *covariance*. Selain itu, probabilitas keanggotaan yang dihasilkan dapat digunakan untuk melihat tingkat ketidakpastian pengelompokan observasi.

Penggunaan GMM diharapkan dapat memberikan perspektif tambahan terhadap pola pengelompokan yang dihasilkan oleh K-Means. Namun, GMM tidak diasumsikan selalu menghasilkan performa yang lebih baik sehingga hasilnya tetap perlu dibandingkan menggunakan metrik evaluasi pada validation set.

**Keunggulan:**

- Menghasilkan probabilitas keanggotaan cluster sehingga memberikan informasi mengenai tingkat keyakinan model terhadap hasil pengelompokan.
- Lebih fleksibel dalam merepresentasikan bentuk cluster dibandingkan K-Means, terutama ketika menggunakan konfigurasi `covariance_type="full"`.
- Dapat memodelkan cluster dengan ukuran, orientasi, dan penyebaran yang berbeda.
- Dapat mengakomodasi kemungkinan adanya cluster yang saling tumpang tindih.
- Menyediakan nilai log-likelihood serta kriteria AIC dan BIC sebagai informasi tambahan dalam mengevaluasi kecocokan dan kompleksitas model.

**Kelemahan:**

- Jumlah komponen atau cluster harus ditentukan sebelum proses pemodelan.
- Sensitif terhadap inisialisasi parameter dan berpotensi mencapai solusi optimum lokal.
- Estimasi matriks *covariance* dapat menjadi tidak stabil apabila jumlah observasi relatif terbatas atau terdapat komponen dengan sedikit anggota.
- Membutuhkan pengaturan regularisasi, seperti `reg_covar`, untuk mengurangi risiko matriks *covariance* yang tidak stabil.
- Memiliki asumsi bahwa data dapat direpresentasikan sebagai campuran distribusi Gaussian, sehingga hasil pengelompokan dapat kurang optimal apabila karakteristik distribusi data tidak sesuai dengan asumsi tersebut.

---

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** *Probabilistic Generative Clustering* / *Finite Mixture Model* (model campuran distribusi Gaussian multivariat yang diestimasi dengan algoritma EM).
- **Hypothesis space:** Himpunan seluruh fungsi kepadatan probabilitas campuran $p(x) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)$ pada ruang fitur berdimensi 9, yang diparameterisasi oleh kombinasi bobot campuran ($\pi_k \geq 0, \sum_{k=1}^{K} \pi_k = 1$), vektor mean ($\mu_k \in \mathbb{R}^9$), dan matriks kovariansi simetris definit positif ($\Sigma_k \in \mathbb{R}^{9 \times 9}$) dengan batas keputusan kuadratik antar-klaster.
- **Inductive bias / asumsi:** Mengasumsikan bahwa observasi wilayah-tahun dibangkitkan dari campuran $K$ sub-populasi berdistribusi Gaussian, setiap klaster dapat diwakili oleh satu komponen Gaussian dengan kepadatan probabilitas tertentu, dan dengan konfigurasi `covariance_type="full"` setiap klaster diasumsikan memiliki bentuk elipsoidal serta struktur korelasi antarfitur yang independen satu sama lain.
- **Perbandingan dengan baseline:**

| Aspek | Model 1: K-Means (Baseline) | Model 2: GMM (Advanced) |
|---|---|---|
| **Dasar pengelompokan** | Jarak Euclidean ke centroid | Kepadatan probabilitas distribusi Gaussian |
| **Jenis assignment** | *Hard assignment* (label tunggal mutlak) | *Soft assignment* (probabilitas posterior tiap komponen) |
| **Representasi klaster** | Vektor titik pusat (centroid) | Bobot campuran ($\pi_k$), vektor mean ($\mu_k$), dan matriks kovariansi ($\Sigma_k$) |
| **Asumsi bentuk klaster** | Bulat/sferis dengan ukuran dan varians seragam | Elips dengan ukuran, orientasi, dan korelasi antarfitur yang bervariasi (`full`) |
| **Fungsi objektif** | Meminimalkan *Within-Cluster Sum of Squares* (WCSS / Inertia) | Memaksimalkan *Log-Likelihood* campuran Gaussian |
| **Informasi tambahan** | Tidak mengukur ketidakpastian batas klaster | Menyediakan probabilitas keanggotaan, *entropy*, AIC, dan BIC |

Melalui perbedaan tersebut, GMM mampu mempelajari korelasi internal antarindikator kesehatan pada tiap kelompok wilayah (misalnya keterkaitan antara kepadatan fasilitas fisik dan rasio tenaga medis) serta mengidentifikasi observasi wilayah-tahun yang berada di area transisi antar-klaster, sesuatu yang tidak dapat ditangkap oleh batas linear kaku pada K-Means.

---

#### 6.2.3 Implementasi (Ringkas)  **[M]**

Implementasi model Advanced menggunakan algoritma Gaussian Mixture Model (GMM) dari library Scikit-learn. Model dibangun menggunakan sembilan fitur numerik hasil *feature engineering* yang telah melalui proses standardisasi pada tahap Data Preparation.

Eksperimen dilakukan dengan menguji lima kandidat jumlah komponen Gaussian, yaitu \(k = 2, 3, 4, 5,\) dan \(6\). Setiap model dilatih menggunakan data training, sedangkan data validation hanya digunakan untuk menghasilkan prediksi cluster dan mengevaluasi hasil pengelompokan. Data test tidak digunakan pada tahap ini.

Berikut implementasi ringkas model GMM:

```python
from sklearn.mixture import GaussianMixture

K_CANDIDATES = [2, 3, 4, 5, 6]

GMM_PARAMS = {
    "covariance_type": "full",
    "reg_covar": 1e-3,
    "n_init": 5,
    "max_iter": 500,
    "tol": 1e-3,
    "random_state": 42,
    "init_params": "kmeans",
}

models = {}
labels_train_by_k = {}
labels_val_by_k = {}
prob_train_by_k = {}
prob_val_by_k = {}

for k in K_CANDIDATES:
    model = GaussianMixture(
        n_components=k,
        **GMM_PARAMS
    )

    # Training hanya menggunakan data training
    model.fit(X_train)

    # Prediksi cluster pada training dan validation
    labels_train = model.predict(X_train)
    labels_val = model.predict(X_val)

    # Menghitung probabilitas keanggotaan cluster
    prob_train = model.predict_proba(X_train)
    prob_val = model.predict_proba(X_val)

    models[k] = model
    labels_train_by_k[k] = labels_train
    labels_val_by_k[k] = labels_val
    prob_train_by_k[k] = prob_train
    prob_val_by_k[k] = prob_val
```


---

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
```
- n_components: 2 (kandidat kerja terpilih setelah tuning; diuji rentang 2, 3, 4 pada Grid Search)
- covariance_type: full (diuji full, tied, diag, spherical pada Grid Search)
- reg_covar: 0.0001 (1e-4, diuji rentang 1e-4, 1e-3, 1e-2, 1e-1)
- init_params: kmeans (diuji kmeans dan k-means++)
- n_init: 15 pada model final (10 pada Grid Search, 5 pada konfigurasi awal sebelum tuning)
- max_iter: 500
- tol: 0.001 (1e-3)
```

**Hyperparameter Tuning (WAJIB minimal 1 metode sederhana):**
- Metode: Grid Search (mengevaluasi seluruh 96 kombinasi parameter pada ruang pencarian; 0 kombinasi gagal).

- Search space:
   - n_components (k): [2, 3, 4]
   - covariance_type: ["full", "tied", "diag", "spherical"]
   - reg_covar: [1e-4, 1e-3, 1e-2, 1e-1]
   - init_params: ["kmeans", "k-means++"]
   
- Skema validasi: 5-Fold GroupKFold Cross-Validation pada data training saja (208 observasi dari 26 wilayah, dikelompokkan berdasarkan Kabupaten_Kota) serta Hold-out Validation Set (48 observasi dari 6 wilayah terpisah). Data test (48 observasi) tidak digunakan sama sekali pada tahap tuning.

- Best parameters: [n_components = 2, covariance_type = "full", reg_covar = 0.0001 (1e-4), init_params = "kmeans", n_init = 15, max_iter = 500, tol = 1e-3, menggunakan seluruh 9 fitur (Val Silhouette = 0.7716 mengungguli 7 fitur non-redundan yang memperoleh Val Silhouette = 0.7136).]

- Skor validasi sebelum vs sesudah tuning: 
   - Sebelum tuning (k=2, cov=full, reg_covar=0.001, n_init=5): BIC_Train = 1,491.4020, Val_Clusters = 2, Val_Silhouette = 0.7716, Val_DBI = 0.3865, Val_CHI = 177.1833.

   - Sesudah tuning (k=2, cov=full, reg_covar=0.0001, n_init=15): BIC_Train = 1,478.2709 (CV_Mean_Sil = 0.7442, CV_Mean_DBI = 0.4220), Val_Clusters = 2, Val_Silhouette = 0.7716, Val_DBI = 0.3865, Val_CHI = 177.1833.

   - Catatan penjelasan: Penurunan BIC_Train dari 1,491.4020 menjadi 1,478.2709 menunjukkan kecocokan likelihood kompleksitas pada data training membaik, namun metrik Val_Silhouette, Val_DBI, dan Val_CHI pada validation set tetap sama (0.7716, 0.3865, 177.1833). Oleh karena itu, perbaikan BIC tidak disimpulkan sebagai peningkatan kualitas pemisahan klaster pada data validasi. Selain itu, konfigurasi k=3 yang hanya mengisi 2 klaster aktif pada validation set tidak dipilih hanya karena nilai BIC nya lebih rendah.

#### 6.2.5 Kontrol Overfitting  **[O]**
Pengendalian overfitting pada Gaussian Mixture Model (GMM) dilakukan melalui pembatasan kompleksitas model dan pengujian kestabilan hasil pengelompokan. Berbeda dengan model deep learning, GMM tidak menggunakan teknik regularisasi seperti Dropout atau Weight Decay. Oleh karena itu, pengendalian kompleksitas dilakukan melalui beberapa pendekatan berikut.

**Strategi Kontrol Overfitting:**

1. **Pembatasan Jumlah Komponen Gaussian**

   Jumlah komponen Gaussian dibatasi pada rentang 2 hingga 6. Pembatasan ini bertujuan menghindari penggunaan komponen yang terlalu banyak sehingga model tidak membentuk kelompok secara berlebihan berdasarkan karakteristik data training.

2. **Pengujian Struktur Matriks Kovarians**

   Pengujian dilakukan terhadap beberapa jenis struktur kovarians, yaitu `full`, `diag`, dan `tied`. Perbedaan struktur tersebut memengaruhi jumlah parameter yang harus diestimasi oleh model. Pengujian ini bertujuan mengetahui struktur kovarians yang mampu merepresentasikan pola data dengan kompleksitas yang sesuai.

3. **Regularisasi Matriks Kovarians**

   Parameter `reg_covar` digunakan untuk menambahkan nilai regularisasi pada diagonal matriks kovarians. Pendekatan ini membantu menjaga kestabilan estimasi matriks kovarians dan mengurangi risiko singularitas, terutama ketika jumlah observasi relatif terbatas dibandingkan jumlah parameter yang perlu diestimasi.

4. **Penggunaan Multiple Initialization**

   Parameter `n_init` digunakan untuk menjalankan beberapa inisialisasi model dengan titik awal berbeda. Strategi ini mengurangi ketergantungan terhadap satu inisialisasi dan membantu memperoleh solusi yang lebih stabil dalam proses optimasi Expectation-Maximization (EM).

5. **Validasi Berbasis Kelompok Wilayah**

   Evaluasi menggunakan GroupKFold berdasarkan identitas Kabupaten/Kota. Dengan pendekatan ini, observasi dari wilayah yang sama tidak tersebar antara training fold dan validation fold. Strategi tersebut digunakan untuk menguji kemampuan generalisasi model terhadap wilayah yang tidak digunakan dalam proses pelatihan.

6. **Pemeriksaan Hasil pada Hold-out Validation Set**

   Setelah proses pemilihan konfigurasi, model diperiksa kembali menggunakan validation set yang berisi enam wilayah berbeda dari data training. Pemeriksaan dilakukan melalui metrik clustering, distribusi jumlah anggota klaster, serta probabilitas keanggotaan untuk mengetahui kestabilan hasil pengelompokan.

**Kesimpulan:**

Pengendalian kompleksitas GMM dilakukan melalui kombinasi pembatasan jumlah komponen, pemilihan struktur kovarians, regularisasi matriks kovarians, dan validasi berbasis kelompok wilayah. Pendekatan tersebut digunakan untuk mengurangi risiko model terlalu menyesuaikan diri terhadap data training serta memastikan bahwa konfigurasi yang dipilih tetap menghasilkan pengelompokan yang baik pada data validation.

Meskipun demikian, penerapan strategi tersebut tidak secara otomatis membuktikan bahwa model sepenuhnya bebas dari overfitting. Oleh karena itu, hasil validasi dan evaluasi lanjutan tetap diperlukan untuk menilai kemampuan generalisasi model.


#### 6.2.6 Hasil Model  **[O → P]**

Pengujian awal Gaussian Mixture Model (GMM) dilakukan menggunakan validation set yang terdiri dari 48 observasi dari 6 wilayah Kabupaten/Kota yang tidak digunakan dalam proses pelatihan. Model dilatih menggunakan 208 observasi training dengan sembilan fitur numerik yang telah melalui proses standardisasi.

Pengujian dilakukan terhadap lima variasi jumlah komponen Gaussian, yaitu k = 2, 3, 4, 5, dan 6. Setiap konfigurasi diperiksa berdasarkan status konvergensi, jumlah klaster yang terbentuk pada validation set, serta tiga metrik evaluasi clustering, yaitu Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index.

**Hasil Pengujian Model:**

| Jumlah Komponen (k) | Jumlah Klaster Validation | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index | BIC Training |
|---|---:|---:|---:|---:|---:|
| 2 | 2 | 0.7716 | 0.3865 | 177.1833 | 1491.402 |
| 3 | 3 | 0.6625 | 1.5826 | 91.2294 | 1255.114 |
| 4 | 2 | 0.7716 | 0.3865 | 177.1833 | 1268.349 |
| 5 | 4 | 0.1099 | 1.2638 | 67.3302 | 1057.133 |
| 6 | 3 | 0.1428 | 0.9525 | 100.0620 | 1084.415 |

**Analisis Hasil:**

Berdasarkan hasil pengujian, konfigurasi GMM dengan k = 2 dan k = 4 menghasilkan nilai evaluasi validation yang identik, yaitu Silhouette Score sebesar 0.7716, Davies-Bouldin Index sebesar 0.3865, dan Calinski-Harabasz Index sebesar 177.1833. Kedua konfigurasi tersebut menghasilkan dua klaster pada validation set.

Konfigurasi k = 2 dan k = 4 menunjukkan kualitas pemisahan klaster yang lebih baik dibandingkan konfigurasi lainnya berdasarkan ketiga metrik evaluasi. Sementara itu, konfigurasi k = 5 menghasilkan nilai BIC training terendah sebesar 1057.133, tetapi kualitas clustering pada validation set lebih rendah, dengan Silhouette Score sebesar 0.1099 dan Davies-Bouldin Index sebesar 1.2638. Hal ini menunjukkan bahwa pemilihan jumlah komponen tidak cukup hanya didasarkan pada nilai BIC, tetapi juga perlu mempertimbangkan kualitas pengelompokan pada validation set.

**Kesimpulan Sementara:**

Berdasarkan hasil evaluasi validation, konfigurasi GMM dengan k = 2 ditetapkan sebagai kandidat awal yang diprioritaskan untuk analisis lanjutan. Pemilihan ini mempertimbangkan kualitas pemisahan klaster yang baik serta jumlah komponen yang lebih sederhana dibandingkan k = 4, dengan tetap memperhatikan bahwa kedua konfigurasi menghasilkan metrik validation yang identik.

Seluruh konfigurasi yang diuji berhasil mencapai kondisi konvergen. Namun, pemilihan konfigurasi akhir masih perlu mempertimbangkan hasil optimasi lanjutan, distribusi probabilitas keanggotaan, dan perbandingan dengan model baseline K-Means.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** (Deep Autoencoder + Latent K-Means)

** (Centang) Jenis Deep Learning: **
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [✔] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
Dataset berbentuk data tabular numerik berdimensi 9 fitur tanpa label target (unsupervised). Autoencoder sesuai untuk mempelajari representasi laten non-linear terkompresi (bottleneck) dari indikator rasio dan kepadatan fasilitas serta tenaga kesehatan sebelum dilakukan pengelompokan klaster.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** [Manifold learning assumption: mengasumsikan 9 fitur rasio dan kepadatan fasilitas serta tenaga kesehatan terletak pada manifold berdimensi lebih rendah sehingga dapat diringkas ke ruang laten non-linear dan direkonstruksi kembali melalui jaringan encoder–decoder.] 

**Hypothesis space:** [Jaringan Deep Autoencoder dengan 5 hidden layers (16 -> 8 -> 4 -> 8 -> 16) ditambah BatchNormalization dan Dropout pada encoder (733 total parameters: 701 trainable parameters dan 32 non-trainable parameters).]

**Deskripsi Layer:**

[Jelaskan arsitektur secara detail atau buat tabel]

**Contoh:**
```
1.input_9_fitur (InputLayer): shape (None, 9), params 0

2. encoder_dense_1 (Dense): 16 units, activation='relu', L2 regularizer 1e-4, output shape (None, 16), params 160

3. encoder_bn_1 (BatchNormalization): output shape (None, 16), params 64

4. encoder_dropout_1 (Dropout): rate 0.1, output shape (None, 16), params 0

5. encoder_dense_2 (Dense): 8 units, activation='relu', L2 regularizer 1e-4, output shape (None, 8), params 136

6. bottleneck_latent (Dense): 4 units (latent_dim=4), activation='relu', output shape (None, 4), params 36

7. decoder_dense_1 (Dense): 8 units, activation='relu', L2 regularizer 1e-4, output shape (None, 8), params 40

8. decoder_dense_2 (Dense): 16 units, activation='relu', L2 regularizer 1e-4, output shape (None, 16), params 144

9. output_rekonstruksi (Dense): 9 units, activation='linear', output shape (None, 9), params 153

Total parameters: [733]
Trainable parameters: [701]
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** [(9), per observasi ((208, 9) untuk training dan (48, 9) untuk validationn)]  

**Preprocessing khusus untuk DL:**
- Menggunakan 9 fitur yang telah distandardisasi (StandardScaler di-fit hanya pada data training di tahap Data Preparation) dan dikonversi ke tipe data float32 untuk komputasi tensor Keras/TensorFlow.
- Tidak menggunakan augmentasi data sintetis agar tidak menciptakan kombinasi data wilayah administratif fiktif.

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration:**
```
- Optimizer: Adam 
- Learning rate: [0.001 (1e-3) pada sanity check awal & Exp-2/Exp-3 (0.01 pada Exp-1)]
- Loss function: mse (Mean Squared Error) 
- Metrics: mae (Mean Absolute Error)
- Batch size: [16 pada sanity check awal & Exp-2/Exp-3 (32 pada Exp-1)]
- Epochs: [50 epochs pada sanity check awal; maksimal 100 epochs pada eksperimen tahap 2]
- Validation split: Menggunakan hold-out validation set terpisah (48 observasi) serta 5-Fold GroupKFold Cross-Validation (groups=Kabupaten_Kota) pada data training (208 observasi)
- Callbacks: EarlyStopping (monitor='val_loss', patience=12, restore_best_weights=True)
- Regularisasi: Dropout (0.1), L2 kernel regularizer (1e-4), dan BatchNormalization
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Val Loss | Val Metric |
|------------|---------------|------------|--------------|----------|------------|
| Exp-1 (Tanpa Regulasi)| [0.01] | [32] | [Tidak ada (Dropout=0.0, L2=0.0)] | [0.4792] | [0.4144] |
| Exp-2 (Dengan Dropout & L2)| [0.001] | [16] | [Dropout=0.1, L2=1e-4, BatchNorm] | [0.4013] | [0.3850] |
| Exp-3 (Bottleneck 3 Fitur) | [0.001] | [16] | [Dropout=0.1, L2=1e-4, BatchNorm] | [0.5709] | [0.4636] |

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** TensorFlow/Keras
```python
# Contoh kode TensorFlow/Keras
import tensorflow as tf
from tensorflow import keras

model_dl = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(num_classes, activation='softmax')
])

model_dl.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model_dl.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    callbacks=[early_stopping]
)
```

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
- Waktu Pelatihan:
1. Kandidat terpilih (Exp-4 — LR rendah + regularisasi moderat): 29,37 detik (29.36645 detik) pada pelatihan penuh train–validation (180 epoch, best_epoch = 180).

2. Kandidat pembanding (Exp-5 — Bottleneck ringkas + regularisasi kuat): 18,41 detik (18.40937 detik) pada pelatihan penuh train–validation (102 epoch terlatih, best_epoch = 84).

3. Total waktu gabungan kedua eksperimen (full training): ~47,78 detik (belum termasuk sesi 5-Fold GroupKFold lintas wilayah).

**Computational Resource:**  
- Perangkat CPU = /physical_device:CPU:0

- Platform = Google Colab

**Training History Visualization:**
![alt text](image.png)

**Kurva Loss (MSE) & Metric (MAE) per epoch:**

1. **Untuk Exp-4 (MSE)**
![alt text](image-1.png)

2. **Untuk Exp-4 (MAE)**
![alt text](image-2.png)

3. **Untuk Exp-5 (MSE)**
![alt text](image-3.png)

4. **Untuk Exp-5 (MAE)**
![alt text](image-4.png)

**Catatan Metric :** Pada eksperimen optimasi ini, MSE digunakan sebagai loss utama dan MAE sebagai metric tambahan untuk mengukur ketepatan rekonstruksi fitur, sedangkan kualitas pengelompokan (clustering) dievaluasi pada ruang laten menggunakan Silhouette Score dan Davies-Bouldin Index (DBI).

**Analisis Training:**
| Aspek Diagnosis | Status | Penjelasan Singkat & Bukti Angka |
| :--- | :--- | :--- |
| **Overfitting** | Ada indikasi moderat (perlu dicermati) | Pada **Exp-4**, *Train MSE* (0.18263) dan *Train Loss* (0.21667) lebih kecil daripada *Validation MSE* (0.50597) dan *Best Validation Loss* (0.50765), sehingga muncul *Generalization Gap* sebesar **0,29098** (*Train MAE* 0.29182 vs *Validation MAE* 0.4452), meskipun *validation loss* tidak naik setelah titik terbaik (0.00000). Pada **Exp-5**, *gap* lebih besar (**0,36652**, *Train Loss* 0.38419 vs *Best Val Loss* 0.75071). Namun, pada uji *5-Fold GroupKFold* lintas wilayah (Kabupaten_Kota), **Exp-4** tetap lebih unggul dan stabil (**0,37434 ± 0,12820**) dibanding **Exp-5** (**0,45778 ± 0,18225**). |
| **Konvergensi** | Exp-5 sudah konvergen; Exp-4 masih berjalan hingga batas epoch | **Exp-5** berhenti otomatis di epoch ke-102 dengan bobot terbaik di epoch ke-84 melalui *EarlyStopping*. Sebaliknya, **Exp-4** mencapai bobot terbaik tepat di epoch ke-180 (best_epoch = 180), yang berarti kurva masih bergerak menurun hingga batas maksimum epoch (MAX_EPOCHS = 180). |
| **Kebutuhan Epoch Tambahan** | Perlu ditinjau hati-hati untuk Exp-4; tidak perlu untuk Exp-5 | Karena **Exp-4** mencapai titik terbaik di batas akhir (180 epoch), penambahan epoch berpotensi memperbaiki penyesuaian bobot, tetapi harus dipantau agar selisih *error* antara data latih dan validasi/uji tidak semakin melebar. |
| **Kesesuaian Learning Rate** | Cukup stabil, namun relatif lambat/bertahap | *Learning rate* awal 0.0005 (5e-4) dengan penjadwalan ReduceLROnPlateau (factor = 0.5, patience = 7, min_lr = 1e-5) menjaga pelatihan tetap stabil tanpa lonjakan ekstrem pada data berukuran kecil (208 baris *train* dari 26 wilayah dan 48 baris *validation* dari 6 wilayah, batch_size = 16), tetapi membuat penurunan *error* berlangsung bertahap sehingga memerlukan banyak epoch. |

#### 6.3.7 Model Summary
```
Model: "HealthFacility_DeepAutoencoder_Optimized"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ input_features (InputLayer)     │ (None, 9)              │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_16 (Dense)        │ (None, 16)             │           160 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_batch_norm              │ (None, 16)             │            64 │
│ (BatchNormalization)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dropout (Dropout)       │ (None, 16)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_8 (Dense)         │ (None, 8)              │           136 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ latent_representation (Dense)   │ (None, 4)              │            36 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_8 (Dense)         │ (None, 8)              │            40 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_16 (Dense)        │ (None, 16)             │           144 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ reconstructed_features (Dense)  │ (None, 9)              │           153 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 2,137 (8.35 KB)
 Trainable params: 701 (2.74 KB)
 Non-trainable params: 32 (128.00 B)
 Optimizer params: 1,404 (5.49 KB)
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

**Pilih metrik yang sesuai dengan jenis tugas:**

#### **Untuk Klasifikasi:**
- **Accuracy**: Proporsi prediksi yang benar
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean dari precision dan recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Visualisasi prediksi

#### **Untuk Regresi:**
- **MSE (Mean Squared Error)**: Rata-rata kuadrat error
- **RMSE (Root Mean Squared Error)**: Akar dari MSE
- **MAE (Mean Absolute Error)**: Rata-rata absolute error
- **R² Score**: Koefisien determinasi
- **MAPE (Mean Absolute Percentage Error)**: Error dalam persentase

#### **Untuk NLP (Text Classification):**
- **Accuracy**
- **F1-Score** (terutama untuk imbalanced data)
- **Precision & Recall**
- **Perplexity** (untuk language models)

#### **Untuk Computer Vision:**
- **Accuracy**
- **IoU (Intersection over Union)** - untuk object detection/segmentation
- **Dice Coefficient** - untuk segmentation
- **mAP (mean Average Precision)** - untuk object detection

#### **Untuk Clustering:**
- **Silhouette Score**
- **Davies-Bouldin Index**
- **Calinski-Harabasz Index**

#### **Untuk Recommender System:**
- **RMSE**
- **Precision@K**
- **Recall@K**
- **NDCG (Normalized Discounted Cumulative Gain)**

**Fitur / Autoencoder:**
   - **MSE (Mean Squared Error):** Mengukur rata-rata kuadrat dari selisih antara nilai asli dan nilai hasil rekonstruksi. Metrik ini lebih sensitif terhadap kesalahan yang besar, sehingga dapat membantu mengetahui seberapa besar informasi yang hilang atau berubah selama proses kompresi data.

   - **MAE (Mean Absolute Error):** Mengukur rata-rata selisih absolut antara nilai asli dan nilai hasil rekonstruksi. Metrik ini tidak terlalu dipengaruhi oleh kesalahan yang sangat besar (outlier) dan hasilnya lebih mudah dipahami karena menggunakan skala yang sama dengan data yang telah dinormalisasi.

**Metrik Evaluasi Clustering pada Ruang Laten (z)**
   - **Silhouette Score:** Mengukur seberapa baik suatu data masuk ke dalam klasternya sendiri dibandingkan dengan klaster lainnya. Nilainya berada pada rentang -1 hingga 1. Semakin mendekati 1, semakin baik pemisahan antar-klaster.
   
   - **Davies–Bouldin Index (DBI):** Mengukur tingkat kemiripan antar-klaster berdasarkan kepadatan data dalam klaster dan jarak antar-pusat klaster (centroid). Semakin kecil nilainya, semakin baik hasil pengelompokan karena setiap klaster memiliki anggota yang lebih rapat dan terpisah dari klaster lainnya.
   
   - **Jumlah Klaster Aktif:** Mengukur jumlah klaster yang masih memiliki anggota data pada validation set. Metrik ini digunakan untuk memastikan bahwa klaster yang terbentuk dari data training tetap terisi ketika diuji menggunakan data validation, sehingga tidak terjadi kondisi ketika beberapa klaster kehilangan seluruh anggotanya (cluster collapse).

**Justifikasi pemilihan metrik:** 
Pemilihan metrik MSE dan MAE bertujuan untuk mengukur kemampuan model dalam mempertahankan informasi penting dari data asli ke dalam ruang laten. Sementara itu, Silhouette Score, Davies–Bouldin Index, dan jumlah klaster aktif digunakan untuk menilai kualitas dan kestabilan hasil pengelompokan.

Penggunaan beberapa metrik diperlukan agar evaluasi lebih menyeluruh, karena hasil rekonstruksi yang baik pada data training belum tentu memberikan hasil yang sama pada data validation. Begitu dengan nilai Silhouette Score yang tinggi belum tentu menjamin seluruh klaster terbentuk dengan baik.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**
```
**1. GroupKFold 5-Fold (Training)**
- Mean Best Validation MSE: 0.38487
- Standar Deviasi: 0.19748
- Rata-rata Epoch Terbaik: 41.2

**2. Evaluasi Training dan Validation**
- Best Epoch: 41 dari total 56 epoch.
- Train MSE: 0.12122
- Validation MSE: 0.46259

**3. Evaluasi Clustering (Validation Set)**

| Metrik | k = 2 | k = 3 |
| Silhouette Score | 0.87369 | NaN |
| Davies–Bouldin Index | 0.25297 | NaN |
| Active Clusters | 2 | 2 |
| All Active | True | False |
```
**Penjelasan:** 
- Pada skema 2 klaster (k = 2), Model 1 (Baseline) mencapai Silhouette Score sebesar 0.87369 dan Davies–Bouldin Index (DBI) sebesar 0.25297 dengan 2 klaster aktif, menunjukkan pemisahan dua kelompok wilayah yang sangat kontras dan kompak.

- Namun, pada skema 3 klaster (k = 3), terjadi cluster collapse pada data validation (hanya 2 dari 3 klaster yang aktif), sehingga nilai Silhouette Score dan DBI tidak terdefinisi (NaN) karena salah satu centroid klaster dari data train tidak memiliki anggota sampel pada data validation.

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**
```
**1. GroupKFold 5-Fold (Training)**
- Mean Best Validation MSE: 0.37249
- Standar Deviasi: 0.11936
- Rata-rata Epoch Terbaik: 65.2

**2. Evaluasi Training dan Validation**
- Best Epoch: [Isi sesuai log Exp-2]
- Total Epochs: [Isi sesuai log Exp-2]
- Train MSE: 0.2449
- Validation MSE: 0.56831

**3. Evaluasi Clustering (Validation Set)**

| Metrik | k = 2 | k = 3 |
| Silhouette Score | 0.86688 | NaN |
| Davies–Bouldin Index | 0.22741 | NaN |
| Active Clusters | 2 | 2 |
| All Active | True | False |
```
**Penjelasan** 
- Pada pengujian 3 klaster (k = 3), model Deep Learning (Exp-3) dengan ruang laten yang lebih kecil berhasil membentuk ketiga klaster secara lengkap pada data validation (All_Active = True). Model memperoleh Silhouette Score 0.61130 dan DBI 0.62588, sehingga tidak mengalami kegagalan pembentukan klaster (cluster collapse).

- Pada pengujian 2 klaster (k = 2), kualitas pemisahan klaster masih cukup baik, dengan Silhouette Score 0.68231 dan DBI 0.53686. Namun, hasilnya masih di bawah Exp-1 dan Exp-2. Selain itu, terdapat perbedaan antara nilai Train MSE (0.20974) dan Validation MSE (0.56249), yang menunjukkan bahwa kemampuan model pada data yang belum pernah dilatih masih perlu ditingkatkan.

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Feature Importance (jika applicable):**  
[Insert plot feature importance untuk tree-based models]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**
```
**1. GroupKFold 5-Fold (Training)**
- Mean Best Validation MSE: 0.37258
- Standar Deviasi: 0.13954
- Rata-rata Epoch Terbaik: 71.0

**2. Evaluasi Training dan Validation**
- Best Epoch: [Isi sesuai log Exp-3]
- Total Epochs: [Isi sesuai log Exp-3]
- Train MSE: 0.20974
- Validation MSE: 0.56249

**3. Evaluasi Clustering (Validation Set)**

| Metrik | k = 2 | k = 3 |
| Silhouette Score | 0.68231 | 0.61130 |
| Davies–Bouldin Index | 0.53686 | 0.62588 |
| Active Clusters | 2 | 3 |
| All Active | True | True |
```
**Penjelasan:**
- Pada pengujian 3 klaster (k = 3), model Deep Learning (Exp-3) berhasil membentuk ketiga klaster secara lengkap pada data validation (All_Active = True). Model memperoleh Silhouette Score 0.61130 dan DBI 0.62588, yang menunjukkan bahwa ketiga klaster berhasil terbentuk dan memiliki pemisahan yang cukup baik tanpa mengalami cluster collapse.

- Pada pengujian 2 klaster (k = 2), model memperoleh Silhouette Score 0.68231 dan DBI 0.53686, yang menunjukkan pemisahan klaster lebih baik dibandingkan pengujian 3 klaster. Namun, hasilnya masih di bawah Exp-1 dan Exp-2. Selain itu, terdapat perbedaan antara Train MSE (0.20974) dan Validation MSE (0.56249), yang menunjukkan bahwa kemampuan model dalam mempertahankan informasi pada data validation masih lebih rendah dibandingkan data training.

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Training History:**  
![alt text](image.png)

**Test Set Predictions:**  
[Tampilkan minimal 5 contoh prediksi benar dan salah]

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | GroupKFold Val MSE (Mean ± Std) | Full Train MSE | Full Val MSE | Val Silhouette (k=2) | Val DBI (k=2) | Val Silhouette (k=3) | Training Time |
|-------|----------|-----------|--------|----------|---------------|----------------|---------------|
| Baseline (Exp-1) | 0.38487 ± 0.19748 | 0.12122 | 0.46259 | 0.87369 | 0.25297 | Collapse (2/3 aktif) | [Catat waktu] |
| Advanced (Exp-2) | 0.37249 ± 0.11936 | 0.24497 | 0.56831 | 0.86688 | 0.22741 | Collapse (2/3 aktif) | [Catat waktu] |
| Deep Learning (Exp-3) | 0.37258 ± 0.13954 | 0.20974 | 0.56249 | 0.68231 | 0.53686 | 0.61130 (3/3 aktif) | [Catat waktu] |

**Visualisasi Perbandingan:**  
![alt text](image-5.png)

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
- Exp-2 unggul pada stabilitas lintas wilayah (GroupKFold Mean Val MSE = 0.37249 dengan Std = 0.11936 paling rendah) serta kualitas pemisahan klaster pada k=2 (DBI = 0.22741 terbaik dan Silhouette = 0.86688).
- Exp-1 memperoleh rekonstruksi paling rendah pada validation (Val MSE = 0.46259) dan Silhouette tertinggi di k=2 (0.87369), namun memiliki varians GroupKFold yang lebih besar (0.19748).
- Exp-3 merupakan satu-satunya konfigurasi yang mempertahankan seluruh 3 klaster aktif pada data validation untuk k=3 (Silhouette = 0.61130, DBI = 0.62588), meski kualitas klaster di k=2 lebih rendah dibanding Exp-1 dan Exp-2.

2. **Perbandingan dengan Baseline:**  
   Penambahan regularisasi (Dropout 0.1 dan L2 1e-4), penggunaan learning rate = 0.001, serta batch_size = 16 pada Exp-2 dan Exp-3 berhasil menurunkan rata-rata Validation MSE pada pengujian GroupKFold, dari 0.38487 menjadi 0.37249–0.37258. Selain itu, hasil antar-fold menjadi lebih stabil, terutama pada Exp-2, dengan standar deviasi turun dari 0.19748 menjadi 0.11936.

   Namun, pada pengujian menggunakan data training dan validation secara penuh, nilai Validation MSE Exp-2 (0.56831) dan Exp-3 (0.56249) masih lebih tinggi dibandingkan Exp-1 (0.46259). Hal ini menunjukkan bahwa meskipun model baru lebih stabil pada pengujian GroupKFold, hasil rekonstruksi pada data validation belum lebih baik dibandingkan model awal.

3. **Trade-off:**  
   - **Akurasi rekonstruksi dan stabilitas model:** Exp-1 menghasilkan rekonstruksi yang lebih baik pada data validation (Val MSE = 0.46259), tetapi hasilnya lebih bervariasi antar-fold. Sementara itu, Exp-2 lebih stabil dengan standar deviasi 0.11936, tetapi nilai Val MSE lebih tinggi (0.56831).

   - **Pengaruh dimensi laten (k = 2 dan k = 3):** Exp-1 dan Exp-2 dengan latent=4 menghasilkan pemisahan klaster yang sangat baik pada k = 2, tetapi mengalami cluster collapse pada k = 3. Sebaliknya, Exp-3 dengan latent=3 berhasil membentuk ketiga klaster tanpa collapse, meskipun kualitas pemisahan pada k = 2 menurun.

   - **Kompleksitas dan waktu pelatihan:** Exp-2 dan Exp-3 membutuhkan lebih banyak epoch untuk mencapai hasil terbaik, yaitu rata-rata 65.2 dan 71.0 epoch, dibandingkan Exp-1 yang hanya 41.2 epoch. Hal ini berkaitan dengan penggunaan learning rate lebih kecil (0.001) dan batch size lebih kecil (16), sehingga proses pelatihan membutuhkan lebih banyak iterasi.

4. **Error Analysis:**  
   - Kesalahan model paling besar terjadi pada wilayah yang belum pernah digunakan saat pelatihan (unseen groups). Hal ini terlihat dari nilai error pada data validation yang lebih tinggi dibandingkan data training, serta perbedaan hasil antar-fold.

   - Pada pengujian 3 klaster (k=3), Exp-1 dan Exp-2 mengalami cluster collapse karena hanya dua klaster yang memiliki anggota data. Hal ini menunjukkan bahwa pola data pada wilayah validation berbeda dengan data training.

5. **Overfitting/Underfitting & Generalization Gap:**  
   - Ketiga model menunjukkan gejala overfitting, karena nilai Train MSE jauh lebih rendah dibandingkan Validation MSE. Artinya, model lebih baik dalam mempelajari data training daripada mempertahankan hasil yang baik pada data baru.

   - Pada Exp-2 dan Exp-3, penggunaan regularisasi dan learning rate yang lebih kecil juga berpotensi membuat proses pelatihan berjalan lebih lambat, sehingga model belum mencapai hasil rekonstruksi terbaik pada data validation.

6. **Kesesuaian Inductive Bias:**  
   - Autoencoder: Mampu mempelajari pola data dan menyederhanakan fitur ke dalam ruang laten. Hal ini terlihat dari hasil pemisahan dua klaster yang sangat baik pada Exp-1 dan Exp-2, dengan Silhouette Score di atas 0.86.

   - K-Means: Cukup baik dalam membentuk dua klaster, tetapi kurang mampu membagi data menjadi tiga klaster secara konsisten pada Exp-1 dan Exp-2. Hal ini diduga karena karakteristik dan persebaran data antarwilayah tidak merata.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Jelaskan minimal **satu** iterasi perbaikan berdasarkan hasil evaluasi:

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|---|---|---|---|
| Terjadi *cluster collapse* pada k = 3 di data validation (Exp-1 dan Exp-2), serta terdapat perbedaan pola data antarwilayah. | **[L] Data / Representasi** | Memeriksa kembali proses normalisasi dan standarisasi fitur, mengevaluasi jumlah klaster optimal (k), serta menggunakan *test set* terpisah untuk pengujian akhir. | Membantu menghasilkan klaster yang lebih stabil dan dapat diterapkan pada data wilayah baru. |
| K-Means kurang mampu membentuk tiga klaster secara konsisten pada ruang laten. | **[M] Desain Model** | Membandingkan K-Means dengan metode clustering lain, seperti GMM dan Hierarchical Clustering, serta mencoba variasi arsitektur encoder-decoder. | Meningkatkan kualitas pemisahan dan kestabilan hasil pengelompokan antarwilayah. |
| Terdapat perbedaan nilai MSE antara data training dan validation, serta hasil GroupKFold yang bervariasi antar-fold. | **[O] Optimasi** | Menyesuaikan nilai *learning rate*, *early stopping*, dan kekuatan regularisasi (Dropout dan L2) berdasarkan hasil evaluasi model. | Mengurangi perbedaan error antara training dan validation serta meningkatkan kestabilan hasil rekonstruksi. |
---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
Berdasarkan hasil pengujian, Exp-2 menjadi model terbaik untuk pengelompokan dua klaster (k=2) karena memiliki hasil yang lebih stabil dan kualitas pemisahan klaster yang baik. Sementara itu, Exp-3 lebih sesuai untuk pengelompokan tiga klaster (k=3) karena berhasil membentuk seluruh klaster pada data validation tanpa mengalami cluster collapse.

**Alasan:**  
- Exp-2 memperoleh rata-rata Validation MSE terbaik pada GroupKFold sebesar 0.37249 dengan standar deviasi 0.11936. Model ini juga menghasilkan Silhouette Score 0.86688 dan DBI 0.22741 pada k=2.

- Exp-1 memiliki nilai Validation MSE terendah pada pengujian penuh, yaitu 0.46259, serta Silhouette Score tertinggi pada k=2, yaitu 0.87369. Namun, hasilnya lebih bervariasi antar-fold dan mengalami cluster collapse pada k=3.

- Exp-3 menjadi satu-satunya model yang berhasil membentuk tiga klaster secara lengkap pada data validation, dengan Silhouette Score 0.61130 dan DBI 0.62588.

**Pencapaian Goals:**  
- Tercapai: Model berhasil mengubah data menjadi representasi berdimensi lebih rendah dan melakukan pengelompokan wilayah. Hasil terbaik diperoleh pada pengujian dua klaster (k=2).

- Perlu pengembangan: Pengelompokan tiga klaster masih perlu ditingkatkan agar hasilnya lebih stabil dan mampu diterapkan pada wilayah baru. Selain itu, perbedaan hasil rekonstruksi antara data training dan validation masih perlu dikurangi.

### 8.2 Key Insights

**Insight dari Data:**
- Data antarwilayah memiliki karakteristik yang berbeda, sehingga model masih mengalami kesulitan ketika diterapkan pada wilayah yang belum digunakan saat pelatihan.

- Penggunaan latent=4 menghasilkan pemisahan dua klaster yang sangat baik, tetapi mengalami cluster collapse ketika jumlah klaster ditingkatkan menjadi tiga.

- Penggunaan latent=3 pada Exp-3 berhasil mempertahankan tiga klaster aktif pada data validation, meskipun kualitas pemisahannya tidak sebaik pengujian dua klaster.

**Insight dari Modeling:**
- Penambahan regularisasi dan penggunaan learning rate lebih kecil membantu meningkatkan kestabilan hasil pengujian antar-fold, terutama pada Exp-2.

- Penggunaan metrik MSE, MAE, Silhouette Score, DBI, dan jumlah klaster aktif secara bersamaan diperlukan agar kualitas rekonstruksi dan pengelompokan dapat dinilai secara menyeluruh.

- Nilai kesalahan yang rendah pada data training belum tentu menghasilkan kinerja yang sama pada data validation. Oleh karena itu, pengujian pada data yang belum pernah dilatih tetap diperlukan.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Utama | Pelajaran yang Didapat |
|---|---|---|
| **L – Learning Problem** | Menentukan pengelompokan wilayah menggunakan Autoencoder dan K-Means dengan validasi GroupKFold. | Pembagian data berdasarkan wilayah membantu menguji kemampuan model pada data baru. |
| **M – Model Design** | Membandingkan dimensi laten latent=4 dan latent=3, serta jumlah klaster k=2 dan k=3. | Dimensi laten dan jumlah klaster memengaruhi hasil pengelompokan. |
| **O – Optimization** | Menguji model tanpa regularisasi dan model dengan Dropout, L2, serta variasi learning rate dan batch size. | Pengaturan parameter dan regularisasi membantu meningkatkan kestabilan model. |
| **P – Predict & Evaluate** | Mengevaluasi model menggunakan MSE, Silhouette Score, DBI, dan jumlah klaster aktif. | Penggunaan beberapa metrik memberikan|

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
Hasil pengelompokan dapat digunakan sebagai bahan analisis awal untuk mengetahui kemiripan karakteristik fasilitas kesehatan antar kabupaten/kota di Jawa Timur. Informasi ini dapat membantu mengidentifikasi wilayah yang perlu mendapatkan perhatian lebih lanjut terkait pemerataan fasilitas kesehatan.

**Kontribusi terhadap SDGs:**  
- SDG 3 (Good Health and Well-being): Mendukung analisis pemerataan fasilitas kesehatan untuk membantu meningkatkan perhatian terhadap kebutuhan layanan kesehatan masyarakat.

- SDG 10 (Reduced Inequalities): Membantu mengidentifikasi perbedaan kondisi fasilitas kesehatan antarwilayah melalui analisis berbasis data.

- Batasan: Hasil penelitian masih bersifat analisis awal dan belum dapat dijadikan dasar kebijakan secara langsung karena belum mencakup seluruh faktor, seperti akses geografis dan kualitas pelayanan kesehatan.

**Pembelajaran yang didapat:**  
Proyek ini memberikan pengalaman dalam menerapkan proses Machine Learning, mulai dari pengolahan data, perancangan model Autoencoder, pengaturan parameter, hingga evaluasi hasil clustering. Selain itu, proyek ini juga memberikan pemahaman tentang pentingnya validasi data, pencegahan overfitting, dan penanganan cluster collapse agar model dapat menghasilkan pengelompokan yang lebih baik.

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [X] Mengumpulkan lebih banyak data
- [X] Menambah variasi data
- [X] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [X] Hyperparameter tuning lebih ekstensif
- [X] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [X] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** https://github.com/FahRiel25/healthcare-facility-equity-jatim 

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
healthcare-facility-equity-jatim/
├── data/
│   └── processed/
│       ├── output_03_model_design_advanced_ml.zip
│       ├── output_03_model_design_baseline_ml.zip
│       ├── output_04_deep_learning_design.zip
│       ├── output_04_tuning_advanced.zip
│       ├── output_04_tuning_baseline.zip
│       └── output_05_deep_learning_optimization.zip
├── docs/
│   ├── Formulir Pengajuan Ide.md
│   ├── image.png
│   ├── image-1.png
│   ├── image-2.png
│   ├── image-3.png
│   ├── image-4.png
│   ├── image-5.png
│   ├── Laporan_Proyek_ML_LMOP.md
│   ├── minggu9.md
│   └── Proposal Proyek Data Science_9.docx
├── notebooks/
│   ├── 01_learning_problem_eda-v3.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_design_advanced_ml.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 04_deep_learning_design.ipynb
│   ├── 04_tuning_advanced_ml.ipynb
│   ├── 04_tuning_baseline_ml.ipynb
│   └── 05_deep_learning_optimization.ipynb
├── .gitignore
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**
```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2

# Deep Learning Framework (pilih salah satu)
tensorflow==2.14.0  # atau
torch==2.1.0        # PyTorch

# Additional libraries (sesuaikan)
xgboost==1.7.6
lightgbm==4.0.0
opencv-python==4.8.0  # untuk computer vision
nltk==3.8.1           # untuk NLP
transformers==4.30.0  # untuk BERT, dll
```

### 10.3 Reproducibility Checklist
- [X] Random seed ditetapkan (misal 42) di semua library
- [X] Notebook dapat dijalankan ulang dari awal sampai akhir
- [X] Test set tidak dipakai saat training/tuning
- [X] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ DILA ALIF REGITA (244311010) | MUHSYAM FAHRIEL S. (244311021)  ] |
| Judul ide | [ Analisis Dan Clustering Tingkat Kecukupan Fasilitas Kesehatan Di Kabupaten/Kota Provinsi Jawa Timur Menggunakan Machine Learning ] |
| SDG & target yang dipilih | [ SDG 3 – Kehidupan Sehat dan Sejahtera (Good Health and Well-Being). | Target 3.8, yaitu mencapai cakupan kesehatan universal dan akses terhadap pelayanan kesehatan esensial yang berkualitas. Target 3.c juga berkaitan sebagai konteks penguatan tenaga kesehatan.] |
| Masalah nyata yang diangkat | [ Ketersediaan fasilitas dan tenaga kesehatan tidak selalu sama antar kabupaten/kota. Perbedaan jumlah penduduk juga dapat menyebabkan jumlah fasilitas yang sama memiliki tingkat kecukupan relatif yang berbeda. ] |
| Tugas ML (Target & jenis tugas) | [ - Unsupervised Learning berupa representasi fitur/ruang laten dan clustering (tanpa label target bawaan).

- Pengelompokan wilayah dilakukan ke dalam beberapa klaster (seperti $k=2$ dan $k=3$) berdasarkan pola kemiripan indikator fasilitas kesehatan, tenaga kesehatan, kependudukan, dan luas wilayah.

- Clustering dilakukan terhadap data kabupaten/kota di Provinsi Jawa Timur untuk mengidentifikasi pola kelompok wilayah secara objektif berdasarkan struktur data. ] |
| Objective & metrik utama | [ Model dioptimasi untuk mempelajari representasi data dan meminimalkan kesalahan rekonstruksi (reconstruction error, seperti MSE) melalui fungsi loss yang sesuai dengan arsitektur autoencoder maupun algoritma clustering yang digunakan. Kualitas pengelompokan dievaluasi menggunakan Silhouette Score dan Davies–Bouldin Index (DBI) sebagai metrik utama clustering, serta jumlah klaster aktif (active clusters) dan reconstruction error (MSE) sebagai metrik pendukung untuk menilai stabilitas dan generalisasi lintas wilayah. ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ - [Jumlah Rumah Sakit Umum, Rumah Sakit Khusus, Puskesmas, Klinik Pratama, dan Posyandu Menurut Kabupaten/Kota di Provinsi Jawa Timur](https://jatim.bps.go.id/id/statistics-table/3/YmlzemNGUkNVblZLVVhOblREWnZXbkEzWld0eVVUMDkjMw==/jumlah-rumah-sakit-umum--rumah-sakit-khusus--puskesmas--klinik-pratama--dan-posyandu-menurut-kabupaten-kota-di-provinsi-jawa-timur--2022.html?year=2025) <br/> **Ukuran:** 304 baris observasi (38 Kab/Kota × 8 tahun) × 6 kolom atribut. <br/> **Jenis data:** Tabular numerik (Data Sekunder). <br/> **Timeline data:** 2018–2025. <br/><br/> - [Jumlah Tenaga Kesehatan Menurut Kabupaten/Kota di Provinsi Jawa Timur](https://jatim.bps.go.id/id/statistics-table/3/YVdwSFJHRjRVVkJqWlRWRU9EQkhNVFY0UjB4VVVUMDkjMw==/jumlah-tenaga-kesehatan-menurut-kabupaten-kota-di-provinsi-jawa-timur--2019.html?year=2025) <br/> **Ukuran:** 304 baris observasi (38 Kab/Kota × 8 tahun) × multi-kolom (jenis tenaga kesehatan). <br/> **Jenis data:** Tabular numerik (Data Sekunder). <br/> **Timeline data:** 2018–2025. <br/><br/> - [Jumlah Penduduk, Laju Pertumbuhan Penduduk, Distribusi Persentase Penduduk, Kepadatan Penduduk, Rasio Jenis Kelamin Penduduk Menurut Kabupaten/Kota di Provinsi Jawa Timur](https://jatim.bps.go.id/id/statistics-table/3/V1ZSbFRUY3lTbFpEYTNsVWNGcDZjek53YkhsNFFUMDkjMw%3D%3D/penduduk--laju-pertumbuhan-penduduk--distribusi-persentase-penduduk--kepadatan-penduduk--rasio-jenis-kelamin-penduduk-menurut-kabupaten-kota-di-provinsi-jawa-timur--2024.html?year=2025&utm_source=chatgpt.com) <br/> **Ukuran:** 304 baris observasi (38 Kab/Kota × 8 tahun) × 6 kolom indikator. <br/> **Jenis data:** Tabular numerik (Data Sekunder). <br/> **Timeline data:** 2018–2025. <br/><br/> - [Luas Wilayah Menurut Kabupaten Kota di Provinsi Jawa Timur](https://batukota.bps.go.id/id/statistics-table/1/MTMxNiMx/luas-wilayah-menurut-kabupaten-kota-di-provinsi-jawa-timur--2021.html) <br/> **Ukuran:** 38 baris observasi × 2 kolom. <br/> **Jenis data:** Tabular numerik (Data Sekunder). <br/> **Timeline data:** 2021 (Statis).  ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ - Model Baseline Unsupervised (seperti K-Means / PCA + Clustering atau model baseline awal) sebagai acuan dasar untuk melihat struktur pengelompokan awal antarwilayah tanpa reduksi non-linear yang kompleks.

- Model Advanced / Clustering Lanjutan (seperti Agglomerative / Gaussian Mixture / clustering berbasis fitur terstandarisasi) untuk membandingkan bentuk batas klaster dan stabilitas kelompok.

- Deep Autoencoder + Latent Space Clustering sebagai model deep learning yang memampatkan fitur ke ruang laten berdimensi rendah lalu mengelompokkan representasi laten tersebut. Optimasi dilakukan melalui pengaturan learning rate, dimensi bottleneck, batch size, dan regularisasi (Dropout / L2), serta dievaluasi menggunakan skema pemisahan wilayah (GroupKFold dan validation). ] |
| Risiko & pertimbangan etika (bias, privasi) | [ Risiko utama meliputi ketidaklengkapan data fasilitas kesehatan dan tenaga kesehatan antarwilayah, potensi overfitting atau cluster collapse pada jumlah klaster tertentu, serta bias skala akibat perbedaan karakteristik kabupaten dan kota. Karena pendekatan ini bersifat unsupervised, interpretasi tiap klaster harus mengacu pada profil fitur aktual wilayah secara transparan agar tidak disalahartikan sebagai label mutlak atau penilaian langsung atas kualitas layanan kesehatan. Data yang digunakan berupa data agregat wilayah sehingga tidak melibatkan identitas pribadi pasien, dan hasilnya ditujukan sebagai informasi pendukung analisis pemerataan fasilitas kesehatan. ] |
| Referensi awal (minimal 2) | [ Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. Science, 313(5786), 504–507. https://doi.org/10.1126/science.1127647

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press. https://www.deeplearningbook.org/

United Nations Department of Economic and Social Affairs. (n.d.). Goal 3: Ensure healthy lives and promote well-being for all at all ages. https://sdgs.un.org/goals/goal3 ] |

**Kriteria persetujuan dosen:**
- [X] Ide berasal dari mahasiswa dan tidak duplikat
- [X] Selaras jelas dengan satu SDG dan targetnya
- [X] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [X] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [X] Layak untuk tiga model termasuk deep learning dalam 6 minggu
