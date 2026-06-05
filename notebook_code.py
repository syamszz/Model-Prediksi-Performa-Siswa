# ============================================================
# Import Library yang Diperlukan
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn: Preprocessing
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Scikit-learn: Modeling
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

# Scikit-learn: Evaluation
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

# Visualisasi K-Means
from sklearn.decomposition import PCA

# Export Model
import joblib
import os

# Konfigurasi Visualisasi
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('viridis')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12


# ============================================================
# Load Dataset Students Performance in Exams
# ============================================================
df = pd.read_csv('StudentsPerformance.csv')
print(f'Dataset berhasil dimuat!')
print(f'Jumlah baris: {df.shape[0]}')
print(f'Jumlah kolom: {df.shape[1]}')

# ============================================================
# Menampilkan 5 data pertama (head)
# ============================================================
print('='*70)
print('5 DATA PERTAMA (HEAD)')
print('='*70)
df.head()

# ============================================================
# Menampilkan 5 data terakhir (tail)
# ============================================================
print('='*70)
print('5 DATA TERAKHIR (TAIL)')
print('='*70)
df.tail()

# ============================================================
# Informasi Struktur Dataset (info)
# ============================================================
print('='*70)
print('INFORMASI STRUKTUR DATASET')
print('='*70)
df.info()

# ============================================================
# Bentuk/Shape Dataset
# ============================================================
print('='*70)
print('BENTUK DATASET (shape)')
print('='*70)
print(f'Jumlah Baris   : {df.shape[0]}')
print(f'Jumlah Kolom   : {df.shape[1]}')
print(f'Total Data     : {df.shape[0] * df.shape[1]}')

# ============================================================
# Identifikasi Variabel: Nama Kolom dan Tipe Data
# ============================================================
print('='*70)
print('IDENTIFIKASI VARIABEL DATASET')
print('='*70)

var_info = pd.DataFrame({
    'Kolom': df.columns,
    'Tipe Data': df.dtypes.values,
    'Jumlah Non-Null': df.count().values,
    'Jumlah Null': df.isnull().sum().values,
    'Jumlah Unique': df.nunique().values
})
print(var_info.to_string(index=False))

print('\n--- Keterangan Variabel ---')
print('Variabel Kategorikal (Fitur / X):')
print('  1. gender                      : Jenis kelamin siswa')
print('  2. race/ethnicity              : Kelompok ras/etnis siswa')
print('  3. parental level of education : Tingkat pendidikan orang tua')
print('  4. lunch                       : Jenis makan siang (indikator ekonomi)')
print('  5. test preparation course     : Status kursus persiapan ujian')
print('\nVariabel Numerik (Skor Ujian):')
print('  6. math score                  : Nilai ujian matematika')
print('  7. reading score               : Nilai ujian membaca')
print('  8. writing score               : Nilai ujian menulis')

# ============================================================
# Cek Tipe Data Setiap Kolom
# ============================================================
print('='*70)
print('TIPE DATA SETIAP KOLOM')
print('='*70)
for col in df.columns:
    print(f'  {col:35s} -> {str(df[col].dtype):10s} | Contoh: {df[col].iloc[0]}')

print(f'\nJumlah kolom kategorikal : {df.select_dtypes(include="object").shape[1]}')
print(f'Jumlah kolom numerik    : {df.select_dtypes(include="number").shape[1]}')

# ============================================================
# Statistik Deskriptif - Variabel Numerik
# ============================================================
print('='*70)
print('STATISTIK DESKRIPTIF - VARIABEL NUMERIK')
print('='*70)
df.describe()

# ============================================================
# Statistik Deskriptif - Variabel Kategorikal
# ============================================================
print('='*70)
print('STATISTIK DESKRIPTIF - VARIABEL KATEGORIKAL')
print('='*70)
df.describe(include='object')

# ============================================================
# Distribusi Nilai Unik pada Setiap Variabel Kategorikal
# ============================================================
print('='*70)
print('DISTRIBUSI NILAI UNIK - VARIABEL KATEGORIKAL')
print('='*70)
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    print(f'\n--- {col} ---')
    print(df[col].value_counts())
    print()

# ============================================================
# Visualisasi Distribusi Nilai Ujian (Histogram + KDE)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

score_cols = ['math score', 'reading score', 'writing score']
colors = ['#3498db', '#2ecc71', '#e74c3c']

for i, (col, color) in enumerate(zip(score_cols, colors)):
    axes[i].hist(df[col], bins=20, color=color, alpha=0.7, edgecolor='white', density=True)
    df[col].plot(kind='kde', ax=axes[i], color='black', linewidth=2)
    axes[i].set_title(f'Distribusi {col.title()}', fontweight='bold')
    axes[i].set_xlabel('Nilai')
    axes[i].set_ylabel('Densitas')
    axes[i].axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.1f}')
    axes[i].axvline(df[col].median(), color='orange', linestyle='--', label=f'Median: {df[col].median():.1f}')
    axes[i].legend(fontsize=9)

plt.suptitle('Distribusi Nilai Ujian Siswa', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()



# ============================================================
# Boxplot Perbandingan Distribusi Ketiga Nilai Ujian
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
df[score_cols].boxplot(ax=ax, patch_artist=True,
                       boxprops=dict(facecolor='#AED6F1', color='#2C3E50'),
                       medianprops=dict(color='#E74C3C', linewidth=2),
                       whiskerprops=dict(color='#2C3E50'),
                       capprops=dict(color='#2C3E50'),
                       flierprops=dict(marker='o', markerfacecolor='#E74C3C', markersize=5))
ax.set_title('Boxplot Perbandingan Nilai Ujian', fontweight='bold', fontsize=14)
ax.set_ylabel('Nilai')
ax.set_xticklabels(['Math Score', 'Reading Score', 'Writing Score'])
plt.tight_layout()
plt.show()

# ============================================================
# Visualisasi Distribusi Variabel Kategorikal
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

cat_cols_list = ['gender', 'race/ethnicity', 'parental level of education', 
                 'lunch', 'test preparation course']
palette_list = ['#3498DB', '#2ECC71', '#E74C3C', '#F39C12', '#9B59B6']

for i, (col, color) in enumerate(zip(cat_cols_list, palette_list)):
    row, c = divmod(i, 3)
    counts = df[col].value_counts()
    bars = axes[row, c].bar(counts.index, counts.values, color=color, alpha=0.8, edgecolor='white')
    axes[row, c].set_title(f'Distribusi {col.title()}', fontweight='bold')
    axes[row, c].set_ylabel('Jumlah Siswa')
    axes[row, c].tick_params(axis='x', rotation=30)
    # Tambahkan label angka di atas bar
    for bar, val in zip(bars, counts.values):
        axes[row, c].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                          str(val), ha='center', va='bottom', fontweight='bold', fontsize=10)

# Hapus subplot kosong
axes[1, 2].set_visible(False)

plt.suptitle('Distribusi Variabel Kategorikal', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Analisis Pengaruh Gender terhadap Nilai Ujian
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, col in enumerate(score_cols):
    sns.boxplot(data=df, x='gender', y=col, ax=axes[i], palette='Set2')
    axes[i].set_title(f'{col.title()} berdasarkan Gender', fontweight='bold')
    axes[i].set_xlabel('Gender')
    axes[i].set_ylabel('Nilai')

plt.suptitle('Perbandingan Nilai Ujian Berdasarkan Gender', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()



# ============================================================
# Analisis Pengaruh Lunch terhadap Nilai Ujian
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, col in enumerate(score_cols):
    sns.boxplot(data=df, x='lunch', y=col, ax=axes[i], palette='Set3')
    axes[i].set_title(f'{col.title()} berdasarkan Lunch', fontweight='bold')
    axes[i].set_xlabel('Lunch Type')
    axes[i].set_ylabel('Nilai')

plt.suptitle('Perbandingan Nilai Ujian Berdasarkan Tipe Makan Siang', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()


# ============================================================
# Analisis Pengaruh Test Preparation Course terhadap Nilai
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, col in enumerate(score_cols):
    sns.boxplot(data=df, x='test preparation course', y=col, ax=axes[i], palette='Pastel1')
    axes[i].set_title(f'{col.title()} berdasarkan Test Prep', fontweight='bold')
    axes[i].set_xlabel('Test Preparation Course')
    axes[i].set_ylabel('Nilai')

plt.suptitle('Perbandingan Nilai Ujian Berdasarkan Kursus Persiapan', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()


# ============================================================
# Heatmap Korelasi antar Variabel Numerik
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[score_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.3f',
            square=True, linewidths=2, ax=ax,
            annot_kws={'size': 14, 'fontweight': 'bold'})
ax.set_title('Heatmap Korelasi Nilai Ujian', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.show()

print('\n📊 Insight: Reading score dan writing score memiliki korelasi yang sangat tinggi.')

# ============================================================
# Pairplot Distribusi Nilai Ujian berdasarkan Gender
# ============================================================
sns.pairplot(df, vars=score_cols, hue='gender', palette='Set1', 
             diag_kind='kde', plot_kws={'alpha': 0.5, 's': 30})
plt.suptitle('Pairplot Nilai Ujian berdasarkan Gender', fontweight='bold', y=1.02)
plt.show()

# ============================================================
# Cek Missing Value pada Dataset
# ============================================================
print('='*70)
print('CEK MISSING VALUE')
print('='*70)

df.isnull().sum()

# ============================================================
# Cek Data Duplikat
# ============================================================
print('='*70)
print('CEK DATA DUPLIKAT')
print('='*70)

df.duplicated().sum()


# ============================================================
# Membuat Kolom average_score dari math, reading, writing score
# ============================================================
df['average_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)

print('='*70)
print('FEATURE ENGINEERING: AVERAGE SCORE')
print('='*70)
print(f'\nStatistik average_score:')
print(f'  Mean   : {df["average_score"].mean():.2f}')
print(f'  Std    : {df["average_score"].std():.2f}')
print(f'  Min    : {df["average_score"].min():.2f}')
print(f'  Max    : {df["average_score"].max():.2f}')
print(f'  Median : {df["average_score"].median():.2f}')


# ============================================================
# Membuat Variabel Target: performance_category
# Menggunakan pd.qcut untuk membagi menjadi 3 kuantil
# Kategori: Rendah, Sedang, Tinggi
# ============================================================
df['performance_category'] = pd.qcut(
    df['average_score'], 
    q=3, 
    labels=['Rendah', 'Sedang', 'Tinggi']
)

print('='*70)
print('FEATURE ENGINEERING: PERFORMANCE CATEGORY')
print('='*70)
print(f'\nDistribusi Performance Category:')
print(df['performance_category'].value_counts().sort_index())
print(f'\nPersentase:')
print((df['performance_category'].value_counts(normalize=True).sort_index() * 100).round(2))

# Visualisasi distribusi performance_category
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar Chart
colors_cat = ['#E74C3C', '#F39C12', '#2ECC71']
counts = df['performance_category'].value_counts().sort_index()
bars = axes[0].bar(counts.index.astype(str), counts.values, color=colors_cat, edgecolor='white', linewidth=2)
for bar, val in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 str(val), ha='center', va='bottom', fontweight='bold', fontsize=12)
axes[0].set_title('Distribusi Performance Category', fontweight='bold', fontsize=14)
axes[0].set_xlabel('Kategori Performa')
axes[0].set_ylabel('Jumlah Siswa')

# Pie Chart
axes[1].pie(counts.values, labels=counts.index.astype(str), colors=colors_cat,
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2},
            explode=[0.02, 0.02, 0.02])
axes[1].set_title('Proporsi Performance Category', fontweight='bold', fontsize=14)

plt.suptitle('Distribusi Kategori Performa Akademik Siswa', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Menampilkan Dataset Setelah Feature Engineering
# ============================================================
print('='*70)
print('DATASET SETELAH FEATURE ENGINEERING')
print('='*70)
print(f'Shape: {df.shape}')
df.head(10)

# ============================================================
# Encoding Data Kategorikal menggunakan LabelEncoder
# ============================================================
print('='*70)
print('ENCODING DATA KATEGORIKAL')
print('='*70)

# Simpan data sebelum encoding untuk referensi
df_original = df.copy()

# Daftar kolom kategorikal yang akan di-encode (fitur X)
cat_features = ['gender', 'race/ethnicity', 'parental level of education', 
                'lunch', 'test preparation course']

# Dictionary untuk menyimpan LabelEncoder setiap fitur
label_encoders = {}

for col in cat_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f'\n  {col}:')
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    for k, v in mapping.items():
        print(f'    {k:35s} -> {v}')

# Encode target variable
le_target = LabelEncoder()
df['performance_category_encoded'] = le_target.fit_transform(df['performance_category'])
print(f'\n  performance_category (target):')
mapping_target = dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))
for k, v in mapping_target.items():
    print(f'    {str(k):35s} -> {v}')


print(f'\nDataset setelah encoding:')
df.head()

# ============================================================ 
# Memisahkan Fitur (X) dan Target (y) 
# ============================================================ 
# Fitur (X): Variabel independen - data akademik (termasuk math) dan sosio-demografis 
feature_columns = ['math score', 'reading score', 'writing score', 'gender', 'race/ethnicity', 
                   'parental level of education', 'lunch', 'test preparation course'] 
 
X = df[feature_columns].copy() 
y = df['performance_category_encoded'].copy() 
 
print('='*70) 
print('PEMISAHAN FITUR (X) DAN TARGET (y)') 
print('='*70) 
print(f'Fitur (X) shape : {X.shape}') 
print(f'Target (y) shape: {y.shape}') 
print(f'\nKolom fitur (X): {list(X.columns)}') 
print(f'\nDistribusi target (y):') 
print(y.value_counts().sort_index()) 
print(f'\nMapping target:') 
for k, v in mapping_target.items(): 
    print(f'  {v} = {k}') 


# ============================================================
# Melakukan Scaling menggunakan StandardScaler
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=feature_columns)

print('='*70)
print('DATA TRANSFORMATION: STANDARD SCALER')
print('='*70)
print('\nData SEBELUM Scaling:')
print(X.describe().round(3))
print('\nData SETELAH Scaling:')
print(X_scaled_df.describe().round(3))
print('\n✅ Scaling berhasil dilakukan. Mean ≈ 0, Std ≈ 1')

# ============================================================
# Elbow Method untuk Menentukan Jumlah Cluster Optimal
# ============================================================
inertias = []
K_range = range(2, 11)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    kmeans_temp.fit(X_scaled)
    inertias.append(kmeans_temp.inertia_)

# Plot Elbow Method
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
ax.set_title('Elbow Method - Menentukan Jumlah Cluster Optimal', fontweight='bold', fontsize=14)
ax.set_xlabel('Jumlah Cluster (K)', fontsize=12)
ax.set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
ax.set_xticks(list(K_range))

# Tandai K=3 sebagai pilihan
ax.axvline(x=3, color='red', linestyle='--', linewidth=2, alpha=0.7, label='K = 3 (dipilih)')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print('\n📊 Berdasarkan Elbow Method, K=3 dipilih sebagai jumlah cluster optimal.')
print('   Hal ini juga selaras dengan 3 kategori performa (Rendah, Sedang, Tinggi).')

# ============================================================
# Melatih Model K-Means Clustering dengan K=3
# ============================================================
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10, max_iter=300)
cluster_labels = kmeans.fit_predict(X_scaled)

# Menambahkan label cluster ke dataset
df['cluster'] = cluster_labels

print('='*70)
print('K-MEANS CLUSTERING (K=3)')
print('='*70)
print(f'Model K-Means berhasil dilatih!')
print(f'Inertia : {kmeans.inertia_:.2f}')
print(f'Iterasi : {kmeans.n_iter_}')
print(f'\nDistribusi Cluster:')
print(df['cluster'].value_counts().sort_index())

# ============================================================
# Analisis Karakteristik Setiap Cluster
# ============================================================
print('='*70)
print('ANALISIS KARAKTERISTIK SETIAP CLUSTER')
print('='*70)

# Statistik rata-rata skor per cluster
print('\n--- Rata-rata Skor Ujian per Cluster ---')
cluster_scores = df.groupby('cluster')[['math score', 'reading score', 'writing score', 'average_score']].mean().round(2)
print(cluster_scores)

# Distribusi performance_category per cluster
print('\n--- Distribusi Performance Category per Cluster ---')
ct = pd.crosstab(df['cluster'], df['performance_category'], margins=True)
print(ct)

# Profiling cluster berdasarkan fitur kategorikal asli
print('\n--- Profil Cluster (Modus Variabel Kategorikal) ---')
for cluster_id in sorted(df['cluster'].unique()):
    subset = df_original[df['cluster'] == cluster_id]
    print(f'\n  Cluster {cluster_id} ({len(subset)} siswa):')
    print(f'    Gender dominan          : {subset["gender"].mode().values[0]}')
    print(f'    Race/Ethnicity dominan  : {subset["race/ethnicity"].mode().values[0]}')
    print(f'    Parental Education dom. : {subset["parental level of education"].mode().values[0]}')
    print(f'    Lunch dominan           : {subset["lunch"].mode().values[0]}')
    print(f'    Test Prep dominan       : {subset["test preparation course"].mode().values[0]}')
    print(f'    Rata-rata Average Score : {df[df["cluster"]==cluster_id]["average_score"].mean():.2f}')

# ============================================================
# Visualisasi Hasil Clustering menggunakan PCA (2D)
# ============================================================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Scatter Plot: K-Means Cluster
colors_cluster = ['#E74C3C', '#3498DB', '#2ECC71']
for i in range(3):
    mask = cluster_labels == i
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors_cluster[i], 
                    label=f'Cluster {i}', alpha=0.6, s=40, edgecolors='white', linewidth=0.5)

# Plot centroids
centroids_pca = pca.transform(kmeans.cluster_centers_)
axes[0].scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='black', marker='X', 
                s=200, linewidths=2, label='Centroid', zorder=5)
axes[0].set_title('Scatter Plot K-Means Clustering (PCA 2D)', fontweight='bold', fontsize=13)
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Bar Chart: Distribusi Cluster
cluster_counts = df['cluster'].value_counts().sort_index()
bars = axes[1].bar(cluster_counts.index.astype(str), cluster_counts.values, 
                    color=colors_cluster, edgecolor='white', linewidth=2)
for bar, val in zip(bars, cluster_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 str(val), ha='center', va='bottom', fontweight='bold', fontsize=12)
axes[1].set_title('Distribusi Jumlah Siswa per Cluster', fontweight='bold', fontsize=13)
axes[1].set_xlabel('Cluster')
axes[1].set_ylabel('Jumlah Siswa')

plt.suptitle('Hasil K-Means Clustering', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Visualisasi Rata-rata Skor per Cluster (Grouped Bar Chart)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(3)
width = 0.2

bars1 = ax.bar(x - width, cluster_scores['math score'], width, label='Math Score', 
               color='#3498DB', edgecolor='white')
bars2 = ax.bar(x, cluster_scores['reading score'], width, label='Reading Score', 
               color='#2ECC71', edgecolor='white')
bars3 = ax.bar(x + width, cluster_scores['writing score'], width, label='Writing Score', 
               color='#E74C3C', edgecolor='white')

ax.set_title('Rata-rata Skor Ujian per Cluster', fontweight='bold', fontsize=14)
ax.set_xlabel('Cluster')
ax.set_ylabel('Rata-rata Skor')
ax.set_xticks(x)
ax.set_xticklabels(['Cluster 0', 'Cluster 1', 'Cluster 2'])
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# Membagi Data menjadi Training (80%) dan Testing (20%)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print('='*70)
print('PEMBAGIAN DATA TRAINING DAN TESTING')
print('='*70)
print(f'Total data       : {len(X_scaled)}')
print(f'Data Training    : {len(X_train)} ({len(X_train)/len(X_scaled)*100:.1f}%)')
print(f'Data Testing     : {len(X_test)} ({len(X_test)/len(X_scaled)*100:.1f}%)')
print(f'\nDistribusi target (y_train):')
print(pd.Series(y_train).value_counts().sort_index())
print(f'\nDistribusi target (y_test):')
print(pd.Series(y_test).value_counts().sort_index())
print(f'\n✅ Data berhasil dibagi dengan stratified sampling.')

# ============================================================
# Training Model Logistic Regression
# ============================================================
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)

print('='*70)
print('MODEL LOGISTIC REGRESSION')
print('='*70)
print('✅ Model Logistic Regression berhasil dilatih!')
print(f'\nParameter Model:')
print(f'  Max Iterations : {lr_model.max_iter}')

print(f'  Solver         : {lr_model.solver}')
print(f'  Classes        : {lr_model.classes_}')

# ============================================================
# Prediksi menggunakan Logistic Regression
# ============================================================
y_pred_lr = lr_model.predict(X_test)

print('='*70)
print('PREDIKSI LOGISTIC REGRESSION')
print('='*70)
print(f'Jumlah data testing: {len(y_test)}')
print(f'\nDistribusi Prediksi:')
print(pd.Series(y_pred_lr).value_counts().sort_index())
print(f'\nDistribusi Aktual:')
print(pd.Series(y_test.values).value_counts().sort_index())

# ============================================================
# Training Model Naive Bayes (Gaussian Naive Bayes)
# ============================================================
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

print('='*70)
print('MODEL NAIVE BAYES CLASSIFIER')
print('='*70)
print('✅ Model Naive Bayes Classifier berhasil dilatih!')
print(f'\nParameter Model:')
print(f'  Tipe             : Gaussian Naive Bayes')
print(f'  Classes          : {nb_model.classes_}')
print(f'  Class Prior      : {nb_model.class_prior_.round(4)}')

# ============================================================
# Prediksi menggunakan Naive Bayes
# ============================================================
y_pred_nb = nb_model.predict(X_test)

print('='*70)
print('PREDIKSI NAIVE BAYES')
print('='*70)
print(f'Jumlah data testing: {len(y_test)}')
print(f'\nDistribusi Prediksi:')
print(pd.Series(y_pred_nb).value_counts().sort_index())
print(f'\nDistribusi Aktual:')
print(pd.Series(y_test.values).value_counts().sort_index())

# ============================================================
# Evaluasi Model Logistic Regression
# ============================================================
print('='*70)
print('EVALUASI MODEL: LOGISTIC REGRESSION')
print('='*70)

# Hitung metrik evaluasi
acc_lr = accuracy_score(y_test, y_pred_lr)
prec_lr = precision_score(y_test, y_pred_lr, average='weighted')
rec_lr = recall_score(y_test, y_pred_lr, average='weighted')
f1_lr = f1_score(y_test, y_pred_lr, average='weighted')

print(f'\n  Accuracy          : {acc_lr:.4f} ({acc_lr*100:.2f}%)')
print(f'  Weighted Precision: {prec_lr:.4f} ({prec_lr*100:.2f}%)')
print(f'  Weighted Recall   : {rec_lr:.4f} ({rec_lr*100:.2f}%)')
print(f'  Weighted F1-Score : {f1_lr:.4f} ({f1_lr*100:.2f}%)')

print(f'\n--- Classification Report ---')
target_names = [str(c) for c in le_target.classes_]
print(classification_report(y_test, y_pred_lr, target_names=target_names))

# ============================================================
# Confusion Matrix - Logistic Regression
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
cm_lr = confusion_matrix(y_test, y_pred_lr)
disp_lr = ConfusionMatrixDisplay(confusion_matrix=cm_lr, display_labels=le_target.classes_)
disp_lr.plot(ax=ax, cmap='Blues', values_format='d')
ax.set_title('Confusion Matrix - Logistic Regression', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# Evaluasi Model Naive Bayes
# ============================================================
print('='*70)
print('EVALUASI MODEL: NAIVE BAYES CLASSIFIER')
print('='*70)

# Hitung metrik evaluasi
acc_nb = accuracy_score(y_test, y_pred_nb)
prec_nb = precision_score(y_test, y_pred_nb, average='weighted')
rec_nb = recall_score(y_test, y_pred_nb, average='weighted')
f1_nb = f1_score(y_test, y_pred_nb, average='weighted')

print(f'\n  Accuracy          : {acc_nb:.4f} ({acc_nb*100:.2f}%)')
print(f'  Weighted Precision: {prec_nb:.4f} ({prec_nb*100:.2f}%)')
print(f'  Weighted Recall   : {rec_nb:.4f} ({rec_nb*100:.2f}%)')
print(f'  Weighted F1-Score : {f1_nb:.4f} ({f1_nb*100:.2f}%)')

print(f'\n--- Classification Report ---')
print(classification_report(y_test, y_pred_nb, target_names=target_names))

# ============================================================
# Confusion Matrix - Naive Bayes
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
cm_nb = confusion_matrix(y_test, y_pred_nb)
disp_nb = ConfusionMatrixDisplay(confusion_matrix=cm_nb, display_labels=le_target.classes_)
disp_nb.plot(ax=ax, cmap='Oranges', values_format='d')
ax.set_title('Confusion Matrix - Naive Bayes Classifier', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# Perbandingan Performa: Logistic Regression vs Naive Bayes
# ============================================================
print('='*70)
print('PERBANDINGAN MODEL: LOGISTIC REGRESSION vs NAIVE BAYES')
print('='*70)

comparison_data = {
    'Metrik': ['Accuracy', 'Weighted Precision', 'Weighted Recall', 'Weighted F1-Score'],
    'Logistic Regression': [f'{acc_lr:.4f} ({acc_lr*100:.2f}%)', 
                            f'{prec_lr:.4f} ({prec_lr*100:.2f}%)',
                            f'{rec_lr:.4f} ({rec_lr*100:.2f}%)', 
                            f'{f1_lr:.4f} ({f1_lr*100:.2f}%)'],
    'Naive Bayes': [f'{acc_nb:.4f} ({acc_nb*100:.2f}%)', 
                    f'{prec_nb:.4f} ({prec_nb*100:.2f}%)',
                    f'{rec_nb:.4f} ({rec_nb*100:.2f}%)', 
                    f'{f1_nb:.4f} ({f1_nb*100:.2f}%)']
}
comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

# Menentukan model terbaik berdasarkan F1-Score
if f1_lr > f1_nb:
    best_model_name = 'Logistic Regression'
    best_model = lr_model
    best_f1 = f1_lr
else:
    best_model_name = 'Naive Bayes'
    best_model = nb_model
    best_f1 = f1_nb

print(f'\n🏆 Model Terbaik: {best_model_name} (Weighted F1-Score: {best_f1:.4f})')

# ============================================================
# Visualisasi Perbandingan Performa Model
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Grouped Bar Chart: Perbandingan Metrik
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
lr_scores = [acc_lr, prec_lr, rec_lr, f1_lr]
nb_scores = [acc_nb, prec_nb, rec_nb, f1_nb]

x = np.arange(len(metrics))
width = 0.3

bars1 = axes[0].bar(x - width/2, lr_scores, width, label='Logistic Regression', 
                     color='#3498DB', edgecolor='white', linewidth=2)
bars2 = axes[0].bar(x + width/2, nb_scores, width, label='Naive Bayes', 
                     color='#E74C3C', edgecolor='white', linewidth=2)

# Tambahkan label nilai di atas bar
for bar in bars1:
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

axes[0].set_title('Perbandingan Metrik Evaluasi Model', fontweight='bold', fontsize=13)
axes[0].set_xlabel('Metrik')
axes[0].set_ylabel('Skor')
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics)
axes[0].set_ylim(0, 1.1)
axes[0].legend(fontsize=11)
axes[0].grid(axis='y', alpha=0.3)

# Confusion Matrix Side-by-Side
cm_combined = np.array([[acc_lr, prec_lr, rec_lr, f1_lr],
                        [acc_nb, prec_nb, rec_nb, f1_nb]])
sns.heatmap(cm_combined, annot=True, fmt='.4f', cmap='YlGnBu',
            xticklabels=metrics, yticklabels=['Logistic Regression', 'Naive Bayes'],
            ax=axes[1], annot_kws={'size': 12, 'fontweight': 'bold'}, linewidths=2)
axes[1].set_title('Heatmap Perbandingan Skor Model', fontweight='bold', fontsize=13)

plt.suptitle('Evaluasi dan Perbandingan Model Klasifikasi', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Confusion Matrix Side-by-Side
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Logistic Regression
disp_lr2 = ConfusionMatrixDisplay(confusion_matrix=cm_lr, display_labels=le_target.classes_)
disp_lr2.plot(ax=axes[0], cmap='Blues', values_format='d')
axes[0].set_title('Confusion Matrix\nLogistic Regression', fontweight='bold', fontsize=13)

# Naive Bayes
disp_nb2 = ConfusionMatrixDisplay(confusion_matrix=cm_nb, display_labels=le_target.classes_)
disp_nb2.plot(ax=axes[1], cmap='Oranges', values_format='d')
axes[1].set_title('Confusion Matrix\nNaive Bayes', fontweight='bold', fontsize=13)

plt.suptitle('Perbandingan Confusion Matrix', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ============================================================
# Interpretasi Hasil Clustering
# ============================================================
print('='*70)
print('INTERPRETASI HASIL CLUSTERING')
print('='*70)

print('''
K-Means Clustering berhasil mengelompokkan siswa ke dalam 3 cluster 
berdasarkan pola kemiripan fitur sosio-demografis (tanpa menggunakan label).

Hasil clustering menunjukkan bahwa siswa dapat dikelompokkan berdasarkan 
kombinasi faktor-faktor berikut:
  - Gender
  - Kelompok ras/etnis
  - Tingkat pendidikan orang tua
  - Jenis makan siang (indikator ekonomi)
  - Keikutsertaan kursus persiapan ujian

Setiap cluster memiliki karakteristik yang berbeda, menunjukkan bahwa
terdapat pola-pola tertentu dalam latar belakang siswa yang dapat
mempengaruhi performa akademik mereka.
''')

# Tampilkan ringkasan cluster
print('--- Ringkasan Rata-rata Skor per Cluster ---')
print(cluster_scores)

print('\n--- Distribusi Performance Category dalam Setiap Cluster ---')
print(pd.crosstab(df['cluster'], df['performance_category'], normalize='index').round(3) * 100)

# ============================================================
# Interpretasi Hasil Classification
# ============================================================
print('='*70)
print('INTERPRETASI HASIL CLASSIFICATION')
print('='*70)

print(f'''
Dua model klasifikasi telah dibangun dan dievaluasi untuk memprediksi
kategori performa akademik siswa (Rendah, Sedang, Tinggi).

--- Hasil Evaluasi ---
1. Logistic Regression:
   - Accuracy       : {acc_lr:.4f} ({acc_lr*100:.2f}%)
   - Precision (W)  : {prec_lr:.4f} ({prec_lr*100:.2f}%)
   - Recall (W)     : {rec_lr:.4f} ({rec_lr*100:.2f}%)
   - F1-Score (W)   : {f1_lr:.4f} ({f1_lr*100:.2f}%)

2. Naive Bayes Classifier:
   - Accuracy       : {acc_nb:.4f} ({acc_nb*100:.2f}%)
   - Precision (W)  : {prec_nb:.4f} ({prec_nb*100:.2f}%)
   - Recall (W)     : {rec_nb:.4f} ({rec_nb*100:.2f}%)
   - F1-Score (W)   : {f1_nb:.4f} ({f1_nb*100:.2f}%)

🏆 Model Terbaik: {best_model_name}
   Dipilih berdasarkan Weighted F1-Score tertinggi: {best_f1:.4f}
''')

# ============================================================
# Export Model, Scaler, dan Data
# ============================================================

# Buat folder untuk menyimpan model
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)

# 1. Simpan Model Logistic Regression
joblib.dump(lr_model, os.path.join(model_dir, 'logistic_regression_model.pkl'))

# 2. Simpan Model Naive Bayes
joblib.dump(nb_model, os.path.join(model_dir, 'naive_bayes_model.pkl'))

# 3. Simpan Model K-Means
joblib.dump(kmeans, os.path.join(model_dir, 'kmeans_model.pkl'))

# 4. Simpan StandardScaler
joblib.dump(scaler, os.path.join(model_dir, 'standard_scaler.pkl'))

# 5. Simpan LabelEncoders
joblib.dump(label_encoders, os.path.join(model_dir, 'label_encoders.pkl'))

# 6. Simpan LabelEncoder Target
joblib.dump(le_target, os.path.join(model_dir, 'label_encoder_target.pkl'))

# 7. Simpan Model Terbaik
joblib.dump(best_model, os.path.join(model_dir, 'best_model.pkl'))

# 8. Simpan dataset hasil pengolahan
df.to_csv('StudentsPerformance_processed.csv', index=False)

# 9. Simpan hasil evaluasi
eval_results = pd.DataFrame({
    'Model': ['Logistic Regression', 'Naive Bayes'],
    'Accuracy': [acc_lr, acc_nb],
    'Weighted_Precision': [prec_lr, prec_nb],
    'Weighted_Recall': [rec_lr, rec_nb],
    'Weighted_F1_Score': [f1_lr, f1_nb]
})
eval_results.to_csv(os.path.join(model_dir, 'evaluation_results.csv'), index=False)

for f in os.listdir(model_dir):
    fpath = os.path.join(model_dir, f)
    fsize = os.path.getsize(fpath)



%pip install pyngrok streamlit


%pip install pyngrok streamlit


from pyngrok import ngrok
# Set authtoken
try:
    ngrok.set_auth_token("3DoYe45fzlz31c8aEwJHYjLDurf_2ZQ1fJU2fRamvXJeLo72n")
    print("Authtoken berhasil disimpan ke file konfigurasi pyngrok.")
except Exception as e:
    print("Gagal konfigurasi token ngrok:", e)


from pyngrok import ngrok
import threading
import time
import os
import sys
import webbrowser

# Hentikan ngrok jika ada yang berjalan
try:
    ngrok.kill()
except:
    pass

# Tulis kode app.py
app_code = "import streamlit as st\nimport pandas as pd\nimport numpy as np\nimport joblib\nimport os\n\n# --- PAGE CONFIGURATION ---\nst.set_page_config(\n    page_title=\"Dashboard Prediksi Performa\",\n    page_icon=\"🎓\",\n    layout=\"wide\",\n    initial_sidebar_state=\"collapsed\"\n)\n\n# --- CUSTOM CSS (DARK THEME REFERENCE) ---\nst.markdown(\"\"\"\n<style>\n    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');\n\n    html, body, [class*=\"css\"] {\n        font-family: 'Inter', sans-serif;\n    }\n    \n    /* Enforce Dark Theme Background for main container */\n    .stApp {\n        background-color: #0E1117;\n    }\n\n    /* Force text color for headers and paragraphs */\n    h1, h2, h3, h4, h5, h6, p, span, label {\n        color: #FAFAFA !important;\n    }\n\n    /* Tabs Styling */\n    .stTabs [data-baseweb=\"tab-list\"] {\n        gap: 2rem;\n        background-color: transparent;\n    }\n    .stTabs [data-baseweb=\"tab\"] {\n        color: #A0AEC0 !important;\n        font-weight: 600;\n        padding-bottom: 1rem;\n        font-size: 1.1rem;\n    }\n    .stTabs [aria-selected=\"true\"] {\n        color: #EF4444 !important;\n        border-bottom-color: #EF4444 !important;\n    }\n\n    /* Card Styling */\n    .custom-card {\n        background-color: #1A202C;\n        border: 1px solid #2D3748;\n        border-radius: 8px;\n        padding: 1.5rem;\n        margin-bottom: 1.5rem;\n        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);\n    }\n    \n    .card-header {\n        font-size: 1.2rem;\n        font-weight: 600;\n        margin-bottom: 1.5rem;\n        color: #FAFAFA;\n        border-bottom: 1px solid #2D3748;\n        padding-bottom: 0.75rem;\n    }\n\n    /* Button */\n    .stButton>button {\n        background-color: transparent !important;\n        color: #EF4444 !important;\n        font-weight: 600;\n        border-radius: 8px;\n        border: 1px solid #EF4444 !important;\n        width: auto;\n        padding: 0.5rem 2rem;\n        transition: all 0.2s;\n        margin-top: 1rem;\n    }\n    .stButton>button:hover {\n        background-color: rgba(239, 68, 68, 0.1) !important;\n    }\n\n    /* Headers */\n    .main-title {\n        font-size: 2.2rem;\n        font-weight: 800;\n        margin-bottom: 0.5rem;\n        margin-top: 1rem;\n        letter-spacing: -0.5px;\n    }\n    .sub-title {\n        font-size: 1rem;\n        color: #A0AEC0 !important;\n        margin-bottom: 3rem;\n        font-weight: 400;\n        line-height: 1.5;\n    }\n\n    /* Form Inputs Styling */\n    div[data-baseweb=\"select\"] > div {\n        background-color: #1A202C; /* Dark background for inputs */\n        border-color: #2D3748;\n        color: white;\n        border-radius: 8px;\n    }\n    div[data-baseweb=\"select\"] * {\n        color: white;\n    }\n    .stRadio > div {\n        background-color: transparent;\n    }\n    .stForm {\n        border-color: #2D3748 !important;\n        background-color: transparent !important;\n    }\n</style>\n\"\"\", unsafe_allow_html=True)\n\n# --- LOAD MODELS & DATA ---\n@st.cache_resource(show_spinner=False)\ndef load_assets():\n    model_dir = 'models'\n    lr_model = joblib.load(os.path.join(model_dir, 'logistic_regression_model.pkl'))\n    nb_model = joblib.load(os.path.join(model_dir, 'naive_bayes_model.pkl'))\n    scaler = joblib.load(os.path.join(model_dir, 'standard_scaler.pkl'))\n    label_encoders = joblib.load(os.path.join(model_dir, 'label_encoders.pkl'))\n    le_target = joblib.load(os.path.join(model_dir, 'label_encoder_target.pkl'))\n    \n    try:\n        eval_results = pd.read_csv(os.path.join(model_dir, 'evaluation_results.csv'))\n    except:\n        eval_results = pd.DataFrame() # Fallback\n        \n    return lr_model, nb_model, scaler, label_encoders, le_target, eval_results\n\ntry:\n    lr_model, nb_model, scaler, label_encoders, le_target, eval_results = load_assets()\n    assets_loaded = True\nexcept Exception as e:\n    st.error(f\"Error loading models. Please run the Jupyter Notebook first. Error: {e}\")\n    assets_loaded = False\n\nif assets_loaded:\n    # --- HEADER ---\n    st.markdown('<div class=\"main-title\">Data Mining: Dashboard Prediksi Performa Akademik Siswa</div>', unsafe_allow_html=True)\n    st.markdown('<div class=\"sub-title\">Aplikasi ini menggunakan model Logistic Regression dan Naive Bayes untuk memprediksi kategori performa akademik siswa berdasarkan latar belakang sosio-demografis.</div>', unsafe_allow_html=True)\n\n    # --- MAIN CONTENT ---\n    with st.container():\n        st.markdown('<h3 style=\"margin-bottom: 1.5rem; font-weight: 700;\">Masukkan Data Siswa Baru</h3>', unsafe_allow_html=True)\n        \n        with st.form(\"prediction_form\"):\n            col1, col2 = st.columns(2)\n            \n            with col1:\n                st.markdown('<div style=\"font-size: 1.1rem; font-weight: 600; color: #FAFAFA; margin-bottom: 1rem;\">Informasi Demografis</div>', unsafe_allow_html=True)\n                gender = st.selectbox(\"Jenis Kelamin (gender)\", options=label_encoders['gender'].classes_)\n                race = st.selectbox(\"Kelompok Ras/Etnis (race/ethnicity)\", options=label_encoders['race/ethnicity'].classes_)\n                parent_edu = st.selectbox(\"Pendidikan Orang Tua (parental level of education)\", options=label_encoders['parental level of education'].classes_)\n                \n            with col2:\n                st.markdown('<div style=\"font-size: 1.1rem; font-weight: 600; color: #FAFAFA; margin-bottom: 1rem;\">Informasi Ekonomi & Akademik</div>', unsafe_allow_html=True)\n                lunch = st.selectbox(\"Tipe Makan Siang (lunch)\", options=label_encoders['lunch'].classes_)\n                test_prep = st.selectbox(\"Kursus Persiapan Ujian (test preparation course)\", options=label_encoders['test preparation course'].classes_)\n                \n                math_score = st.slider(\"Nilai Ujian Matematika (math score)\", min_value=0, max_value=100, value=70)\n                reading_score = st.slider(\"Nilai Ujian Membaca (reading score)\", min_value=0, max_value=100, value=70)\n                writing_score = st.slider(\"Nilai Ujian Menulis (writing score)\", min_value=0, max_value=100, value=70)\n                \n                st.markdown('<div style=\"font-size: 1.1rem; font-weight: 600; color: #FAFAFA; margin-top: 1rem; margin-bottom: 1rem;\">Pengaturan Model Prediksi</div>', unsafe_allow_html=True)\n                selected_model_name = st.radio(\"Pilih Algoritma Model yang ingin dieksekusi:\", [\"Logistic Regression\", \"Naive Bayes Classifier\"], horizontal=True, label_visibility=\"collapsed\")\n            \n            submitted = st.form_submit_button(\"Lakukan Prediksi\")\n\n        # --- PREDICTION RESULT ---\n        if submitted:\n            try:\n                # Prepare input in EXACT SAME column order as training\n                input_data = pd.DataFrame({\n                    'math score': [math_score],\n                    'reading score': [reading_score],\n                    'writing score': [writing_score],\n                    'gender': [gender],\n                    'race/ethnicity': [race],\n                    'parental level of education': [parent_edu],\n                    'lunch': [lunch],\n                    'test preparation course': [test_prep]\n                })\n                \n                # Encode only categorical columns\n                cat_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']\n                for col in cat_cols:\n                    input_data[col] = label_encoders[col].transform(input_data[col])\n                \n                # Scale\n                input_scaled = scaler.transform(input_data)\n                \n                # Predict based on selected model\n                if selected_model_name == \"Logistic Regression\":\n                    active_model = lr_model\n                else:\n                    active_model = nb_model\n                    \n                prediction_encoded = active_model.predict(input_scaled)[0]\n                prediction_label = le_target.inverse_transform([prediction_encoded])[0]\n                \n                # Result styling based on category\n                if prediction_label == 'Rendah':\n                    color = \"#EF4444\"\n                    icon = \"⚠️\"\n                elif prediction_label == 'Sedang':\n                    color = \"#F59E0B\"\n                    icon = \"📊\"\n                else:\n                    color = \"#10B981\"\n                    icon = \"🏆\"\n                \n                st.markdown(f\"\"\"\n                <div style=\"background-color: #1A202C; border: 1px solid {color}; border-left: 8px solid {color}; padding: 2rem; border-radius: 8px; margin-top: 1rem; box-shadow: 0 4px 6px rgba(0,0,0,0.2);\">\n                    <h2 style=\"color: {color} !important; margin: 0 0 10px 0; font-size: 2rem;\">{icon} Hasil Prediksi: Kategori {prediction_label}</h2>\n                    <p style=\"color: #A0AEC0 !important; font-size: 1rem; margin: 0;\">Diprediksi menggunakan algoritma: <b>{selected_model_name}</b></p>\n                </div>\n                \"\"\", unsafe_allow_html=True)\n                \n            except Exception as e:\n                st.error(f\"Error saat prediksi: {e}\")\n"

with open("app.py", "w", encoding="utf-8") as f:
    f.write(app_code)

def run_streamlit():
    os.system(f'"{sys.executable}" -m streamlit run app.py --server.port 8501 --server.headless true')

thread = threading.Thread(target=run_streamlit, daemon=True)
thread.start()

time.sleep(5)

# Buka di browser otomatis
webbrowser.open("http://localhost:8501")
print("Streamlit app is live at http://localhost:8501")

# Eksekusi ngrok untuk membuat public URL (opsional)
try:
    public_url = ngrok.connect(addr="127.0.0.1:8501")
    print(f"Streamlit app is also live at public URL: {public_url}")
except Exception as e:
    print("Ngrok connection failed:", e)


