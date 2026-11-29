
## INFORMASI PROYEK

**Judul Proyek:**  
Analisis dan Klasifikasi Tingkat Kecukupan Fasilitas Kesehatan di Kabupaten/Kota Provinsi Jawa Timur Menggunakan Machine Learning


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
3. Membangun dan membandingkan tiga model clustering: K-Means (baseline), Agglomerative Hierarchical Clustering (advanced ML), dan Deep Autoencoder + Clustering (deep learning).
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
#### Model 1 – Baseline Model: Decision Tree Classifier

Decision Tree dipilih sebagai model baseline karena proses pengambilan keputusannya relatif mudah dipahami dan dapat dijelaskan melalui aturan percabangan berdasarkan fitur. Model ini digunakan sebagai pembanding awal untuk mengetahui apakah pola pada data dapat dipelajari dengan pendekatan sederhana. Pembatasan kedalaman pohon dan jumlah minimum sampel pada daun akan dipertimbangkan untuk mengurangi overfitting.

#### Model 2 – Advanced / ML Model: Random Forest Classifier

Random Forest dipilih sebagai model machine learning lanjutan karena menggabungkan sejumlah pohon keputusan yang dilatih pada variasi sampel dan fitur. Pendekatan ensemble ini dapat menangkap hubungan non-linear serta interaksi antarfitur dan umumnya lebih stabil dibanding satu pohon keputusan. Hyperparameter seperti jumlah pohon (*n_estimators*), kedalaman maksimum (*max_depth*), dan jumlah minimum sampel pada daun akan diuji melalui tuning menggunakan data validasi atau cross-validation.

#### Model 3 – Deep Learning Model: Multilayer Perceptron (MLP)

MLP dipilih karena dataset berbentuk tabular dan target merupakan klasifikasi multikelas. MLP akan menggunakan input berupa fitur numerik yang telah diproses, sedikitnya dua hidden layer, fungsi aktivasi ReLU, serta output Softmax untuk menghasilkan probabilitas tiga kelas. Model dilatih minimal 10 epoch, disertai pencatatan training time serta visualisasi training/validation loss dan metric per epoch. Konfigurasi learning rate, batch size, dan regularisasi akan dibandingkan untuk melihat pengaruhnya terhadap performa dan overfitting.

**Batasan pendekatan:** Ketiga model mempelajari label yang dibentuk dari indikator kecukupan, sehingga hasilnya mengukur kemampuan model mereproduksi aturan label tersebut pada data yang belum dilihat. Hasil klasifikasi tidak secara otomatis membuktikan kondisi akses, mutu, atau kinerja layanan kesehatan yang sebenarnya.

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
| Jumlah_Klinik | Float | Jumlah klinik berdasarkan data yang tersedia | 12.0 |
| Jumlah_Posyandu | Integer | Jumlah Posyandu pada suatu wilayah | 1.250 |
| Jumlah_Penduduk | Float | Jumlah penduduk pada suatu wilayah dalam satuan jiwa | 588.600 |
| Jumlah_Tempat_Tidur_RS | Integer | Jumlah tempat tidur rumah sakit, termasuk rumah sakit swasta berdasarkan sumber data | 430 |
| Jumlah_Dokter | Integer | Jumlah tenaga kesehatan kategori dokter | 150 |
| Jumlah_Perawat | Integer | Jumlah tenaga kesehatan kategori perawat | 800 |
| Jumlah_Bidan | Integer | Jumlah tenaga kesehatan kategori bidan | 500 |
| Luas_Wilayah_Km2 | Float | Luas wilayah administratif dalam satuan Km^2 | 1001.0 |
| Jumlah_Kecamatan | Integer | Jumlah kecamatan di dalam kabupaten/kota tersebut | 18 |

Variabel Kabupaten_Kota dan Tahun digunakan sebagai identitas pengamatan. Sementara itu, sembilan variabel lainnya menggambarkan jumlah fasilitas dan tenaga kesehatan serta jumlah penduduk pada setiap wilayah.

Variabel Jumlah_Klinik memiliki tipe data float karena terdapat nilai kosong pada data tahun 2018. Sementara itu, Jumlah_Penduduk memiliki tipe data float akibat proses penggabungan dan penyesuaian satuan data.

## 4.3 Kondisi Data

Berdasarkan hasil pemeriksaan dataset utama, ditemukan beberapa kondisi dan permasalahan data sebagai berikut.

**Missing Values:**

Terdapat 152 missing values pada fitur jumlah_puskesmas_ri sebesar 25% (76 missing value) dari keseluruhan 304 data. Dan jumlah_puskesmas_nri sebesar 25% (76 missing value) dari keseluruhan 304 data. Seluruh nilai kosong tersebut berasal dari tahun 2018 dan 2019 karena BPS belum memisahkan rincian Puskesmas rawat inap dan non-rawat inap pada kedua tahun tersebut.

Nilai kosong dipertahankan dan tidak diubah menjadi nol karena data yang tidak tersedia tidak dapat langsung diartikan sebagai tidak adanya fasilitas klinik. Untuk menjaga konsistensi perhitungan indeks, indikator klinik tidak digunakan dalam pembentukan Indeks Kecukupan Fasilitas Kesehatan.

**Duplicate Data:**

Berdasarkan pemeriksaan kombinasi Kabupaten_Kota dan Tahun, tidak ditemukan data duplikat. Dataset memiliki 304 baris dengan 38 kabupaten/kota dan delapan tahun pengamatan (2018-2025).

**Outliers:**

Pemeriksaan perubahan data antarperiode menunjukkan beberapa nilai yang mengalami perubahan cukup ekstrem. Contohnya adalah jumlah rumah sakit di Kabupaten Tuban yang berubah dari 5 unit pada tahun 2019 menjadi 94 unit pada tahun 2020. Selain itu, jumlah dokter di Kota Surabaya berubah dari 1.084 orang pada tahun 2020 menjadi 8.733 orang pada tahun 2021.

Temuan tersebut merupakan indikasi perubahan ekstrem yang perlu diperiksa lebih lanjut. Penetapan outlier secara statistik menggunakan metode seperti Interquartile Range (IQR) masih perlu dilakukan sebelum menentukan apakah nilai tersebut benar-benar merupakan outlier.

**Imbalanced Data:**

Kondisi ketidakseimbangan kelas belum dapat ditentukan pada tahap Data Understanding karena belum memiliki label kelas di awal, proporsi jumlah anggota tiap kelompok baru akan terlihat setelah algoritma clustering dijalankan.

**Noise:**

Beberapa data menunjukkan perubahan jumlah fasilitas dan tenaga kesehatan yang cukup besar antarperiode. Selain itu, terdapat perbedaan penyajian dan definisi kategori pada beberapa publikasi. Kondisi tersebut perlu diperhatikan karena dapat memengaruhi konsistensi perbandingan data antarperiode.

Sebagai contoh, data klinik pada periode awal menggunakan kategori Klinik/Balai Kesehatan, sedangkan publikasi pada periode berikutnya menggunakan kategori Klinik Pratama. Oleh karena itu, perbedaan kategori sumber data perlu diperhatikan dalam interpretasi hasil penelitian.

**Data Quality Issues:**

Beberapa permasalahan kualitas data yang ditemukan meliputi:

1. Perbedaan struktur kolom dan format data pada setiap tahun publikasi.
2. Perbedaan satuan jumlah penduduk, yaitu data tahun 2018–2024 disajikan dalam ribuan jiwa, sedangkan data tahun 2025 disajikan dalam jiwa.
3. Terdapat nilai kosong pada data jumlah klinik tahun 2018, serta tidak ada pemisahan rinci jumlah_puskesmas_ri dan jumlah_puskesmas_nri pada tahun 2018-2019.
4. Terdapat perbedaan kategori fasilitas kesehatan antarperiode.
5. Ditemukan perubahan nilai yang cukup ekstrem pada beberapa variabel.
6. Terdapat perubahan metodologi proyeksi penduduk pada periode pengamatan.

Selain itu, jumlah rumah sakit dalam dataset utama dihitung dari penjumlahan rumah sakit umum dan rumah sakit khusus. Pada proses tersebut, nilai kosong pada kedua komponen diperlakukan sebagai nol sesuai asumsi pengolahan yang digunakan.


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

## 5. DATA PREPARATION  **[L]**

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data yang dilakukan.
### 5.1 Data Cleaning
Proses data cleaning dilakukan melalui beberapa tahapan berikut.

**1. Penyesuaian Struktur Data**

Setiap dataset memiliki struktur kolom dan format yang berbeda. Oleh karena itu, dilakukan penyesuaian nama kolom agar memiliki format yang seragam dan mempermudah proses penggabungan.

**2. Normalisasi Nama Wilayah**

Nama kabupaten/kota diseragamkan untuk memastikan data dari berbagai sumber dapat digabungkan berdasarkan identitas wilayah yang sama. Penyesuaian dilakukan terhadap variasi penulisan seperti Kabupaten, Kab., Kab, dan Kota.

**3. Penghapusan Baris yang Tidak Diperlukan**

Baris yang berisi jumlah keseluruhan Provinsi Jawa Timur, judul tabel, keterangan, catatan sumber, dan baris kosong tidak dimasukkan ke dalam dataset utama. Proses ini dilakukan agar data hanya mencakup 38 kabupaten/kota.

**4. Penyesuaian Format Nilai Numerik**

Nilai numerik yang menggunakan tanda pemisah ribuan, spasi, maupun tanda khusus disesuaikan menjadi format numerik agar dapat digunakan dalam perhitungan.

Tanda hubung yang berdasarkan keterangan sumber merepresentasikan nilai nol diubah menjadi nol, sedangkan nilai yang tidak tersedia tetap dipertahankan sebagai missing value.

**5. Penyesuaian Satuan Jumlah Penduduk**

Data jumlah penduduk tahun 2018–2024 disajikan dalam ribuan jiwa sehingga dikalikan dengan 1.000 untuk memperoleh satuan jiwa. Sementara itu, data tahun 2025 sudah menggunakan satuan jiwa sehingga tidak memerlukan konversi.

**6. Pembentukan Jumlah Rumah Sakit**

Jumlah rumah sakit dibentuk melalui penjumlahan jumlah rumah sakit umum dan rumah sakit khusus. Nilai kosong pada kedua komponen diperlakukan sebagai nol sesuai asumsi pengolahan yang digunakan.

**7. Penanganan Missing Values**

Ditemukan 38 missing values pada variabel Jumlah_Klinik yang seluruhnya berasal dari tahun 2018. Nilai tersebut tidak diimputasi dan indikator klinik tidak digunakan dalam perhitungan indeks utama.

**8. Pemeriksaan Duplikasi**

Pemeriksaan duplikasi dilakukan berdasarkan kombinasi Kabupaten_Kota dan Tahun. Hasil pemeriksaan menunjukkan tidak terdapat data duplikat.

Setelah seluruh tahapan dilakukan, diperoleh dataset utama sebanyak 304 baris dan 11 kolom yang mencakup 38 kabupaten/kota selama periode 2018–2025.

### 5.2 Feature Engineering
**Aktivitas:**
1. Creating New Features

Pembentukan fitur baru dilakukan dengan menggabungkan beberapa informasi, membentuk penanda kategori wilayah, serta menghitung indikator rasio kecukupan dan kepadatan fasilitas kesehatan. Pada tahap awal, jumlah rumah sakit umum, rumah sakit khusus, dan rumah sakit bersalin (periode sebelum 2024) digabungkan menjadi satu variabel jumlah_rs_total, sedangkan jumlah dokter, perawat, dan bidan dijumlahkan menjadi jumlah_nakes_total, disertai pembentukan variabel tipe_wilayah (Kabupaten atau Kota) berdasarkan awalan nama daerah. Selanjutnya, dibentuk delapan fitur rasio kecukupan terhadap populasi dan wilayah administratif yang mengacu pada standar Kementerian Kesehatan serta WHO, meliputi rasio_tt_per_1000_penduduk, rasio_dokter_per_1000_penduduk, rasio_perawat_per_1000_penduduk, rasio_bidan_per_1000_penduduk, rasio_nakes_per_1000_penduduk, rasio_puskesmas_per_kecamatan, rasio_puskesmas_per_30rb_penduduk, dan rasio_posyandu_per_1000_penduduk. 

Selain itu, ditambahkan dua fitur kepadatan spasial untuk mengukur keterjangkauan jarak fisik layanan, yaitu kepadatan_faskes_primer_per_100km2 (gabungan Puskesmas dan Klinik per 100 km2) serta kepadatan_rs_per_100km2 (total Rumah Sakit per 100 km2). 

2. Feature Extraction

Ekstraksi fitur dilakukan dengan memilih informasi yang relevan dari beberapa dataset sumber seperti BPS dan Dinas Kesehatan Provinsi Jawa Timur. Data yang digunakan mencakup jumlah rumah sakit, Puskesmas, klinik, Posyandu, jumlah penduduk, tempat tidur rumah sakit, dokter, perawat, bidan, dan data luas wilayah serta jumlah kecamatan.

Data dari berbagai sumber disesuaikan berdasarkan kabupaten/kota dan tahun pengamatan sehingga menghasilkan dataset utama dengan 29 kolom dan 304 baris (mencakup 19 variabel dasar dan 10 variabel turunan).

3. Feature Selection

Seleksi fitur dilakukan untuk menentukan variabel yang digunakan sebagai input dalam proses clustering, sekaligus memisahkannya dari data identitas wilayah. Sebanyak 19 fitur digunakan, terdiri atas 1 variabel kategori wilayah (is_kota), 8 variabel jumlah fasilitas dan tenaga kesehatan, serta 10 variabel rasio kecukupan dan kepadatan fasilitas kesehatan.

Sementara itu, kolom kabupaten_kota dan tahun tetap disimpan sebagai identitas atau metadata untuk membantu mengenali dan menganalisis hasil klaster. Adapun kolom jumlah_puskesmas_ri dan jumlah_puskesmas_nri tidak digunakan karena memiliki nilai kosong pada tahun 2018–2019 dan jumlahnya sudah terwakili dalam variabel jumlah_puskesmas.

**[Jelaskan feature engineering yang Anda lakukan]**

### 5.3 Data Transformation

**Untuk Data Tabular:**
- Encoding (Label Encoding, One-Hot Encoding, Ordinal Encoding)
- Scaling (Standardization, Normalization, MinMaxScaler)
```
5.3.1 Encoding Fitur Kategorikal: Kolom tipe_wilayah diubah menjadi angka biner is_kota (0 untuk Kabupaten, 1 untuk Kota) menggunakan OneHotEncoder(drop='if_binary').  

5.3.2 Penyetaraan Skala (Feature Scaling): Karena algoritma clustering menghitung jarak antar titik data, perbedaan satuan (ribuan tempat tidur vs angka rasio desimal) akan mengacaukan hasil jika tidak disetarakan. Proyek ini menggunakan RobustScaler sebagai metode utama karena menghitung skala berdasarkan nilai tengah (median) dan rentang kuartil (IQR), sehingga tidak mudah terganggu oleh nilai ekstrem dari kota besar seperti Surabaya. Sebagai pembanding eksperimen, disiapkan pula versi StandardScaler. 

5.3.3 Pencegahan Kebocoran Data (Anti-Leakage): Baik encoder maupun scaler hanya mempelajari parameter statistik dari data Train (fit_transform), lalu menerapkannya ke data Validation dan Test (transform). 
```
**Untuk Data Text:**
- Tokenization
- Lowercasing
- Removing punctuation/stopwords
- Stemming/Lemmatization
- Padding sequences
- Word embedding (Word2Vec, GloVe, fastText)

**Untuk Data Image:**
- Resizing
- Normalization (pixel values 0-1 atau -1 to 1)
- Data augmentation (rotation, flip, zoom, brightness, etc.)
- Color space conversion

**Untuk Time Series:**
- Creating time windows
- Lag features
- Rolling statistics
- Differencing

**[Jelaskan transformasi yang Anda lakukan]**

### 5.4 Data Splitting

**Strategi pembagian data:**
```
Menggunakan stratified split berdasarkan tipe_wilayah (Kabupaten vs. Kota):
- Training set: 70% (212 samples — 162 Kabupaten, 50 Kota)
- Validation set: 15% (46 samples — 35 Kabupaten, 11 Kota)
- Test set: 15% (46 samples — 35 Kabupaten, 11 Kota)
- Random state: 42 untuk reproducibility
```

**Penjelasan:** Pembagian dataset dilakukan dalam dua tahap menggunakan fungsi train_test_split. Tahap pertama membagi 70% data (212 observasi) sebagai training set dan 30% (92 observasi) sebagai data sementara. Selanjutnya, data sementara dibagi menjadi 15% (46 observasi) untuk validation set dan 15% (46 observasi) untuk test set. Pembagian menggunakan random_state=42 agar hasilnya konsisten dan dapat diulang.

Metode stratified split berdasarkan variabel tipe_wilayah diterapkan untuk menjaga proporsi Kabupaten (232 observasi atau 76,32%) dan Kota (72 observasi atau 23,68%) pada setiap subset.

Pembagian dilakukan sebelum proses encoding dan feature scaling untuk mencegah data leakage. Encoder dan scaler dilatih menggunakan training set, sedangkan validation set digunakan untuk menentukan jumlah klaster optimal (\(k\)) dan melakukan hyperparameter tuning. Sementara itu, test set hanya digunakan untuk evaluasi akhir model.

**[Jelaskan strategi splitting Anda dan alasannya]**

### 5.5 Data Balancing (jika diperlukan)
**Teknik yang digunakan:**
- SMOTE (Synthetic Minority Over-sampling Technique)
- Random Undersampling
- Class weights
- Ensemble sampling

**[Jelaskan jika Anda melakukan data balancing]**

### 5.6 Ringkasan Data Preparation

**5.6.1 Apa yang dilakukan**
Menggabungkan 30 file data mentah BPS dan Dinkes Jawa Timur (2018–2025) menjadi satu tabel bersih berisi 304 baris dan 29 kolom. Proses ini meliputi penyeragaman nama 38 kabupaten/kota, penyamaan satuan penduduk ke jiwa penuh, pembuatan 10 fitur rasio kecukupan dan kepadatan fasilitas kesehatan, pemilihan 19 fitur utama, pembagian data menjadi Train (70%), Validation (15%), dan Test (15%), serta penyetaraan skala fitur dengan RobustScaler.   

**5.6.1 Mengapa penting**
Pembersihan dan penyamaan satuan mencegah kesalahan hitung, sedangkan perubahan angka ke bentuk rasio per penduduk membuat perbandingan antarwilayah menjadi adil. Pembagian data di awal mencegah kebocoran informasi (data leakage) sekaligus menjaga perbandingan jumlah Kabupaten dan Kota tetap seimbang, sementara RobustScaler menahan pengaruh angka ekstrem dari kota besar seperti Surabaya agar pengelompokan klaster tetap akurat.   

**5.6.3 Bagaimana implementasinya**
Seluruh proses dijalankan menggunakan Python (pandas, numpy, dan scikit-learn) pada notebook 02_data_preparation.ipynb. Nama wilayah dan format angka dirapikan memakai fungsi normalize_wilayah() dan clean_num(), lalu digabungkan dengan pd.merge(). Dataset dibagi menggunakan train_test_split terstratifikasi (random_state=42), dan transformasi OneHotEncoder serta RobustScaler hanya dilatih pada data Train sebelum diterapkan ke data Validation dan Test.  

---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** K-Means Clustering  
**Teori Singkat:**  
K-Means membagi data ke dalam K kelompok (cluster) dengan menentukan K titik pusat (centroid), lalu memasukkan setiap observasi ke kelompok dengan jarak Euclidean terdekat terhadap centroid-nya. Posisi centroid diperbarui secara berulang dari nilai rata-rata anggotanya hingga konvergen.  

**Alasan Pemilihan:**  
Dataset BPS dan Dinkes Jawa Timur (2018–2025) belum memiliki label kategori baku lintas indikator, sehingga unsupervised clustering menjadi pendekatan paling tepat. K-Means dipilih sebagai baseline karena cepat, sederhana, dan titik pusatnya mudah dibaca untuk memetakan tingkat kecukupan fasilitas kesehatan wilayah.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Centroid-based Partitioning Clustering (pengelompokan berbasis titik pusat).
- **Hypothesis space:** Pembagian ruang fitur berdimensi 19 menjadi K kelompok berdasarkan jarak terdekat ke masing-masing centroid, dengan batas pemisah berupa garis lurus (hyperplane).
- **Inductive bias / asumsi:** Mengasumsikan setiap klaster berbentuk bulat dengan ukuran dan tingkat penyebaran data yang relatif sama di sekitar centroid-nya.
- **Implikasi terhadap dataset Anda:** Cocok sebagai tolak ukur awal pada 19 fitur numerik kontinu yang sudah diskalakan dengan RobustScaler, namun kurang fleksibel jika bentuk klaster antar kabupaten dan kota memanjang atau memiliki kepadatan berbeda.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
```
baseline_params = {
    "n_clusters": OPTIMAL_K,
    "init": "k-means++",
    "n_init": 10,
    "max_iter": 300,
    "tol": 1e-4,
    "random_state": 42
}

kmeans_baseline = KMeans(**baseline_params)
kmeans_baseline.fit(X_train_robust)

train_cluster_labels = kmeans_baseline.labels_
val_cluster_labels = kmeans_baseline.predict(X_val_robust)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** Meminimalkan total jarak kuadrat dari setiap titik data ke titik pusat klasternya: $$J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \Vert{}x_i - \mu_k\Vert{}^2$$ 
**Parameter yang digunakan:**
```
- n_clusters: 3 (hasil analisis Elbow Method & domain 3 tingkat kecukupan)

- init: 'k-means++' (inisialisasi centroid cerdas agar terhindar dari local optima)

- n_init: 10 (mengulang inisialisasi 10 kali untuk memilih inertia terendah)

- max_iter: 300 (konvergen pada iterasi ke-9)

- tol: 0.0001

- random_state: 42
```

#### 6.1.5 Hasil Awal  **[O → P]**

Berdasarkan pengujian pada Validation Set (46 sampel), Model 1 Baseline K-Means (K=3) memperoleh Silhouette Score sebesar 0,6199, DBI sebesar 0,7444, dan CHI sebesar 51,2309. Hasil ini menunjukkan kualitas klaster yang cukup baik, dengan nilai Silhouette pada Training Set sebesar 0,6549 dan DBI sebesar 0,7011.

Model ini menghasilkan tiga kelompok wilayah, yaitu Klaster 0 yang didominasi kota metropolitan seperti Surabaya, Klaster 2 yang terdiri atas kota-kota menengah dengan rasio fasilitas tinggi seperti Malang, Kediri, Madiun, dan Blitar, serta Klaster 1 yang mencakup sebagian besar kabupaten dengan rasio fasilitas per kapita lebih rendah.

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** [Nama model, misal: Random Forest / XGBoost]  
**Teori Singkat:**  
[Jelaskan bagaimana algoritma ini bekerja]

**Alasan Pemilihan:**  
[Mengapa memilih model ini?]

**Keunggulan:**
- [Sebutkan keunggulan]

**Kelemahan:**
- [Sebutkan kelemahan]

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** [misal: ensemble pohon keputusan]
- **Hypothesis space:** [fungsi non-linear piecewise, interaksi fitur otomatis, dll.]
- **Inductive bias / asumsi:** [misal: data tabular dengan struktur ambang/threshold]
- **Perbandingan dengan baseline:** [apa yang bisa dipelajari model ini yang tidak bisa baseline?]

#### 6.2.3 Implementasi (Ringkas)  **[M]**
```python
# Contoh kode
from sklearn.ensemble import RandomForestClassifier

model_advanced = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
model_advanced.fit(X_train, y_train)
y_pred_advanced = model_advanced.predict(X_test)
```

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
```
[Tuliskan parameter penting, contoh:]
- n_estimators: 100
- max_depth: 10
- learning_rate: 0.1
- min_samples_split: 2
```

**Hyperparameter Tuning (WAJIB minimal 1 metode sederhana):**
- Metode: [Grid Search / Random Search / Bayesian Optimization]
- Search space: [rentang parameter yang dicoba]
- Skema validasi: [k-fold CV / validation set]
- Best parameters: [...]
- Skor validasi sebelum vs sesudah tuning: [...]

#### 6.2.5 Kontrol Overfitting  **[O]**
[Jelaskan regularisasi/pembatasan kompleksitas yang dipakai, misal: max_depth, min_samples_leaf, early stopping pada boosting]

#### 6.2.6 Hasil Model  **[O → P]**

**[Tuliskan hasil pada validation set; evaluasi akhir dijelaskan di Bab 7]**

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** [Nama arsitektur, misal: CNN / LSTM / MLP]

** (Centang) Jenis Deep Learning: **
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
[Mengapa arsitektur ini cocok untuk dataset Anda?]

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** [misal: CNN → lokalitas & translation invariance; LSTM → ketergantungan sekuensial; MLP → tanpa asumsi struktur]  
**Hypothesis space:** [kapasitas model: jumlah layer, unit, parameter]

**Deskripsi Layer:**

[Jelaskan arsitektur secara detail atau buat tabel]

**Contoh:**
```
1. Input Layer: shape (224, 224, 3)
2. Conv2D: 32 filters, kernel (3,3), activation='relu'
3. MaxPooling2D: pool size (2,2)
4. Conv2D: 64 filters, kernel (3,3), activation='relu'
5. MaxPooling2D: pool size (2,2)
6. Flatten
7. Dense: 128 units, activation='relu'
8. Dropout: 0.5
9. Dense: 10 units, activation='softmax'

Total parameters: [jumlah]
Trainable parameters: [jumlah]
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** [Sebutkan dimensi input]  
**Preprocessing khusus untuk DL:**
- [Sebutkan preprocessing khusus seperti normalisasi, augmentasi, dll.]

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration:**
```
- Optimizer: Adam / SGD / RMSprop
- Learning rate: [nilai]
- Loss function: [categorical_crossentropy / mse / binary_crossentropy / etc.]
- Metrics: [accuracy / mae / etc.]
- Batch size: [nilai]
- Epochs: [nilai]
- Validation split: [nilai] atau menggunakan validation set terpisah
- Callbacks: [EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, etc.]
- Regularisasi: [Dropout / L2 / BatchNorm / augmentasi]
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Val Loss | Val Metric |
|------------|---------------|------------|--------------|----------|------------|
| Exp-1 | [ ] | [ ] | [ ] | [ ] | [ ] |
| Exp-2 | [ ] | [ ] | [ ] | [ ] | [ ] |

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** TensorFlow/Keras / PyTorch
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
[Sebutkan waktu training total, misal: 15 menit]

**Computational Resource:**  
[CPU / GPU, platform: Local / Google Colab / Kaggle]

**Training History Visualization:**

[Insert plot loss dan accuracy/metric per epoch]

**Contoh visualisasi yang WAJIB:**
1. **Training & Validation Loss** per epoch
2. **Training & Validation Accuracy/Metric** per epoch

**Analisis Training:**
- Apakah model mengalami overfitting? [Ya/Tidak, jelaskan]
- Apakah model sudah converge? [Ya/Tidak, jelaskan]
- Apakah perlu lebih banyak epoch? [Ya/Tidak, jelaskan]
- Apakah learning rate sesuai (loss stabil/osilasi/lambat)? [Jelaskan]

#### 6.3.7 Model Summary
```
[Paste model.summary() output atau rangkuman arsitektur]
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

**Justifikasi pemilihan metrik:** [Mengapa metrik ini selaras dengan Objective di Bab 3.2? Mengapa accuracy saja cukup/tidak cukup?]

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**
```
[Tuliskan hasil metrik, contoh:]
- Accuracy: 0.75
- Precision: 0.73
- Recall: 0.76
- F1-Score: 0.74
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**
```
- Accuracy: 0.85
- Precision: 0.84
- Recall: 0.86
- F1-Score: 0.85
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Feature Importance (jika applicable):**  
[Insert plot feature importance untuk tree-based models]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**
```
- Accuracy: 0.89
- Precision: 0.88
- Recall: 0.90
- F1-Score: 0.89
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Training History:**  
[Sudah diinsert di Section 6.3.6]

**Test Set Predictions:**  
[Tampilkan minimal 5 contoh prediksi benar dan salah]

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Accuracy | Precision | Recall | F1-Score | Training Time | Inference Time |
|-------|----------|-----------|--------|----------|---------------|----------------|
| Baseline (Model 1) | 0.75 | 0.73 | 0.76 | 0.74 | 2s | 0.01s |
| Advanced (Model 2) | 0.85 | 0.84 | 0.86 | 0.85 | 30s | 0.05s |
| Deep Learning (Model 3) | 0.89 | 0.88 | 0.90 | 0.89 | 15min | 0.1s |

**Visualisasi Perbandingan:**  
[Insert bar chart atau plot perbandingan metrik]

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   [Sebutkan model mana yang terbaik dan mengapa]

2. **Perbandingan dengan Baseline:**  
   [Jelaskan peningkatan performa dari baseline ke model lainnya]

3. **Trade-off:**  
   [Jelaskan trade-off antara performa vs kompleksitas vs waktu training]

4. **Error Analysis:**  
   [Jelaskan jenis kesalahan yang sering terjadi, kasus yang sulit diprediksi]

5. **Overfitting/Underfitting & Generalization Gap:**  
   [Bandingkan performa train vs validation vs test; analisis apakah model overfitting atau underfitting]

6. **Kesesuaian Inductive Bias:**  
   [Apakah asumsi tiap model (Bab 6.x.2) terbukti sesuai dengan data? Jelaskan dengan bukti hasil]

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Jelaskan minimal **satu** iterasi perbaikan berdasarkan hasil evaluasi:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|--------------------------|-----------------------|----------|--------------------|
| [misal: recall kelas minoritas rendah] | [L] data | [misal: class weight / SMOTE] | [ ... ] |
| [misal: gap train-val besar] | [O] optimasi | [misal: tambah dropout, early stopping] | [ ... ] |
| [misal: model terlalu sederhana] | [M] desain | [misal: tambah layer / ganti arsitektur] | [ ... ] |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
[Sebutkan model terbaik berdasarkan evaluasi]

**Alasan:**  
[Jelaskan mengapa model tersebut lebih unggul]

**Pencapaian Goals:**  
[Apakah goals di Section 3.3 tercapai? Jelaskan]

### 8.2 Key Insights

**Insight dari Data:**
- [Insight 1]
- [Insight 2]
- [Insight 3]

**Insight dari Modeling:**
- [Insight 1]
- [Insight 2]

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | [ ... ] | [ ... ] |
| **M** – Model Design | [ ... ] | [ ... ] |
| **O** – Optimization | [ ... ] | [ ... ] |
| **P** – Predict & Evaluate | [ ... ] | [ ... ] |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
[Jelaskan bagaimana proyek ini dapat digunakan di dunia nyata]

**Kontribusi terhadap SDGs:**  
[Jelaskan secara jujur dan terukur bagaimana hasil proyek mendukung target SDG yang dipilih (Bab 2.2), serta keterbatasan kontribusinya]

**Pembelajaran yang didapat:**  
[Jelaskan apa yang Anda pelajari dari proyek ini]

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [ ] Mengumpulkan lebih banyak data
- [ ] Menambah variasi data
- [ ] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
project/
├── data/                 # [L] dataset (jangan upload jika besar)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb      # [L]
│   ├── 02_data_preparation.ipynb          # [L]
│   ├── 03_model_design_baseline_ml.ipynb  # [M]
│   ├── 04_deep_learning_optimization.ipynb# [M+O]
│   └── 05_evaluation_comparison.ipynb     # [P]
├── src/                  # script modular
├── models/               # model tersimpan
├── reports/figures/
├── requirements.txt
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
- [ ] Random seed ditetapkan (misal 42) di semua library
- [ ] Notebook dapat dijalankan ulang dari awal sampai akhir
- [ ] Test set tidak dipakai saat training/tuning
- [ ] Versi library tercatat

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
| Nama / NIM | [ ... ] |
| Judul ide | [ ... ] |
| SDG & target yang dipilih | [ ... ] |
| Masalah nyata yang diangkat | [ ... ] |
| Tugas ML (Target & jenis tugas) | [ ... ] |
| Objective & metrik utama | [ ... ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ ... ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ] |
| Risiko & pertimbangan etika (bias, privasi) | [ ... ] |
| Referensi awal (minimal 2) | [ ... ] |

**Kriteria persetujuan dosen:**
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
