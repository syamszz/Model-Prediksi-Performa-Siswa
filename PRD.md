# Product Requirements Document (PRD)

**Nama Proyek:** Analisis dan Klasifikasi Performa Akademik Siswa Menggunakan K-Means Clustering, Logistic Regression, dan Naive Bayes Classifier  
**Mata Kuliah:** Penambangan Data (BBK2LAB3) - Telkom University  
**Penyusun:** Nabil Fikry Khaidar (SI4809)  
**Tanggal:** Juni 2026  

---

## 1. Pendahuluan (Business Understanding)
Evaluasi hasil belajar siswa merupakan indikator penting untuk mengukur efektivitas pembelajaran. Selama ini, identifikasi potensi keberhasilan atau ketidaklulusan siswa masih menjadi tantangan yang kompleks jika hanya dilakukan secara observasi manual, mengingat banyaknya faktor eksternal (seperti latar belakang pendidikan orang tua, kondisi sosial-ekonomi melalui fasilitas makan siang, dan keikutsertaan kursus) yang memengaruhi performa akademik. 

Proyek ini bertujuan untuk menganalisis data historis siswa guna memetakan karakteristik belajar dan mengklasifikasikan performa akademik siswa ke dalam tiga tingkatan (Rendah, Sedang, Tinggi) secara objektif dan akurat menggunakan pendekatan Data Mining.

## 2. Tujuan Proyek
* **Eksplorasi Data:** Melakukan *data cleaning, encoding*, dan *transformation* pada data mentah.
* **Feature Engineering:** Membuat metrik `average_score` dari nilai ujian dan mengonversinya menjadi label target `performance_category`.
* **Pemetaan Karakteristik (Unsupervised Learning):** Menggunakan **K-Means Clustering** untuk mengelompokkan siswa berdasarkan pola kemiripan fitur tanpa label.
* **Klasifikasi Prediktif (Supervised Learning):** Membangun, melatih, dan membandingkan model **Logistic Regression** dan **Naive Bayes Classifier** untuk memprediksi kategori performa akademik siswa.
* **Deployment Sistem:** Mengembangkan prototipe aplikasi web interaktif menggunakan **Streamlit** untuk memvisualisasikan data, hasil *clustering*, dan form prediksi performa siswa baru.

## 3. Ruang Lingkup dan Batasan
* **Dataset:** Students Performance in Exams (Kaggle).
* **Fokus Model:** Model klasifikasi *multi-class* (Rendah, Sedang, Tinggi). Istilah "Kelulusan" dihindari untuk mencegah ambiguitas standar penilaian institusi.
* **Ketentuan Akademik:** Proyek mematuhi rubrik Tugas Besar Mata Kuliah Penambangan Data yang mewajibkan implementasi metodologi CRISP-DM dan penggunaan algoritma K-Means, Logistic Regression, serta Naive Bayes.
* **Ketentuan Akademik:** 

---

## 4. Spesifikasi Data

### 4.1. Variabel Independen (Fitur / X)
Fitur yang digunakan untuk pemodelan meliputi data sosio-demografis dan historis persiapan:
* `gender` (Kategorikal)
* `race/ethnicity` (Kategorikal)
* `parental level of education` (Kategorikal)
* `lunch` (Kategorikal - indikator kondisi ekonomi/standar vs free/reduced)
* `test preparation course` (Kategorikal)

### 4.2. Variabel Dependen (Target / Y)
Target dibentuk melalui tahapan *Feature Engineering* menggunakan kolom nilai:
1. **Average Score:** Rata-rata dari `math score`, `reading score`, dan `writing score`.
2. **Performance Category:** Variabel target akhir yang dibentuk menggunakan fungsi `pd.qcut` (membagi data ke dalam 3 kuantil distribusi yang seimbang):
   * `Rendah`
   * `Sedang`
   * `Tinggi`

---

## 5. Metodologi dan Algoritma

### 5.1. Alur CRISP-DM
Proyek ini mengikuti standar metodologi *Cross-Industry Standard Process for Data Mining* (CRISP-DM):
1. Business Understanding
2. Data Understanding
3. Data Preparation (Cleaning, Encoding, Scaling)
4. Modeling (Clustering & Classification)
5. Evaluation
6. Deployment

### 5.2. Algoritma yang Digunakan
* **Unsupervised:** K-Means Clustering (digunakan untuk *profiling* data sebelum klasifikasi).
* **Supervised 1:** Logistic Regression (metode linear untuk memodelkan probabilitas kategori).
* **Supervised 2:** Naive Bayes Classifier (metode probabilistik berdasarkan Teorema Bayes).

### 5.3. Metrik Evaluasi
Karena proyek menangani klasifikasi *multi-class*, performa model akan diukur secara komprehensif menggunakan:
* **Accuracy**
* **Weighted Precision**
* **Weighted Recall**
* **Weighted F1-Score**
* **Confusion Matrix** (untuk visualisasi distribusi kesalahan prediksi).

---

## 6. Persyaratan Antarmuka Pengguna (UI/UX) - Deployment
Aplikasi akan dideploy menggunakan **Streamlit** dengan pendekatan desain *modern* dan *minimalist* agar selaras dengan standar estetika antarmuka terkini.

### 6.1. Halaman Dashboard Visualisasi Data
* **Data Overview:** Menampilkan cuplikan dataset yang sudah diproses secara rapi dalam format tabel interaktif.
* **Distribusi Performa:** Grafik modern (bar chart / pie chart) yang menunjukkan distribusi siswa pada kategori Rendah, Sedang, dan Tinggi.
* **Hasil K-Means:** Scatter plot interaktif untuk menunjukkan *cluster* siswa berdasarkan profil mereka.

### 6.2. Halaman Prediksi (Simulator)
* **Input Form:** *Drop-down* atau *radio button* yang *clean* dan intuitif untuk memasukkan nilai fitur (`gender`, `lunch`, `parental education`, dll.).
* **Output Card:** Kartu hasil prediksi yang menonjolkan teks hasil klasifikasi (Rendah/Sedang/Tinggi) secara instan berdasarkan algoritma terbaik yang dipilih dari tahap evaluasi model.

---

## 7. Hasil yang Diharapkan (Deliverables)
1. **Jupyter Notebook (`.ipynb`):** Berisi seluruh *source code* mulai dari EDA, *preprocessing*, *modeling*, hingga *evaluation* dengan dokumentasi yang rapi.
2. **Model Tersimpan (`.pkl`):** File model *machine learning* dan *scaler* (*StandardScaler* & *LabelEncoder*) yang siap diekspor.
3. **Repository Sistem:** *Source code* aplikasi Streamlit (`app.py`).
4. **Laporan Tugas Besar (PDF):** Dokumen akademis final yang disusun sesuai dengan sistematika rubrik (Bab I - IV).

---

## 8. Alur Kerja Proyek (Workflow)
Berikut adalah diagram alir (*flowchart*) pengerjaan proyek dari tahap pengumpulan data mentah hingga *deployment* aplikasi:

```mermaid
flowchart TD
    A([Mulai]) --> B[Dataset Mentah Students Performance]
    
    B --> C[Business Understanding]
    C --> C1[Menentukan tujuan analisis]
    C1 --> C2[Menentukan masalah: klasifikasi performa akademik siswa]
    C2 --> C3[Menentukan metode: CRISP-DM]
    
    C3 --> D[Data Understanding]
    D --> D1[Load dataset]
    D1 --> D2[Melihat struktur data: head, info, shape]
    D2 --> D3[Identifikasi variabel dataset]
    D3 --> D4[Cek tipe data setiap kolom]
    D4 --> D5[Cek statistik deskriptif]
    
    D5 --> E[Data Exploration]
    E --> E1[Analisis distribusi nilai math, reading, writing]
    E1 --> E2[Analisis variabel kategorikal: gender, lunch, test preparation]
    E2 --> E3[Visualisasi data awal]
    
    E3 --> F[Data Preparation]
    F --> F1[Cek missing value]
    F1 --> F2{Ada missing value?}
    F2 -- Ya --> F3[Menangani missing value]
    F2 -- Tidak --> F4[Lanjut proses]
    F3 --> F4
    
    F4 --> F5[Cek data duplikat]
    F5 --> F6{Ada duplikat?}
    F6 -- Ya --> F7[Hapus data duplikat]
    F6 -- Tidak --> F8[Lanjut proses]
    F7 --> F8
    
    F8 --> G[Feature Engineering]
    G --> G1[Membuat average_score dari math, reading, writing]
    G1 --> G2[Membuat performance_category]
    G2 --> G3[Kategori: Rendah, Sedang, Tinggi]
    
    G3 --> H[Encoding Data]
    H --> H1[Mengubah data kategorikal menjadi numerik]
    H1 --> H2[Contoh: gender, lunch, parental education, test preparation]
    
    H2 --> I[Data Transformation]
    I --> I1[Memisahkan fitur X dan target y]
    I1 --> I2[Melakukan scaling menggunakan StandardScaler]
    
    I2 --> J[K-Means Clustering]
    J --> J1[Menentukan jumlah cluster]
    J1 --> J2[Melatih model K-Means]
    J2 --> J3[Mendapatkan label cluster]
    J3 --> J4[Analisis karakteristik setiap cluster]
    J4 --> J5[Visualisasi hasil clustering]
    
    J5 --> K[Classification Preparation]
    K --> K1[Menyiapkan data untuk supervised learning]
    K1 --> K2[Membagi data menjadi training dan testing]
    
    K2 --> L[Model Logistic Regression]
    L --> L1[Training Logistic Regression]
    L1 --> L2[Prediksi data testing]
    
    K2 --> M[Model Naive Bayes]
    M --> M1[Training Naive Bayes Classifier]
    M1 --> M2[Prediksi data testing]
    
    L2 --> N[Evaluasi Model]
    M2 --> N
    
    N --> N1[Hitung Accuracy]
    N1 --> N2[Hitung Weighted Precision]
    N2 --> N3[Hitung Weighted Recall]
    N3 --> N4[Hitung Weighted F1-Score]
    N4 --> N5[Membuat Confusion Matrix]
    N5 --> N6[Membandingkan Logistic Regression dan Naive Bayes]
    
    N6 --> O[Interpretasi Hasil]
    O --> O1[Menjelaskan hasil clustering]
    O1 --> O2[Menjelaskan hasil classification]
    O2 --> O3[Menentukan model klasifikasi terbaik]
    O3 --> O4[Menarik insight dari hasil analisis]
    
    O4 --> P[Export Model dan Data]
    P --> P1[Simpan model Logistic Regression]
    P1 --> P2[Simpan model Naive Bayes]
    P2 --> P3[Simpan scaler]
    P3 --> P4[Simpan hasil evaluasi]
    P4 --> P5[Simpan dataset hasil pengolahan]
    
    P5 --> Q[Deployment Streamlit]
    Q --> Q1[Membuat halaman dashboard]
    Q1 --> Q2[Menampilkan dataset]
    Q2 --> Q3[Menampilkan visualisasi data]
    Q3 --> Q4[Menampilkan hasil clustering]
    Q4 --> Q5[Menampilkan evaluasi model]
    Q5 --> Q6[Membuat fitur prediksi performa akademik siswa]
    
    Q6 --> R[Testing Aplikasi Streamlit]
    R --> R1[Cek input data]
    R1 --> R2[Cek hasil prediksi]
    R2 --> R3[Cek tampilan dashboard]
    
    R3 --> S([Selesai])