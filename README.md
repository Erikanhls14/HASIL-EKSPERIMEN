# HASIL-EKSPERIMEN
from google.colab import files
uploaded = files.upload()
# SCRIPT EXPERIMEN K-MEANS (print setiap langkah)
# Jalankan di Jupyter / Google Colab
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import seaborn as sns

sns.set()  # aesthetic plots (optional)

# ---------- USER CONFIG ----------
# Ganti path jika perlu. Jika di Colab, upload file dan set DATA_PATH ke nama file.
DATA_PATH = 'data set ipk 3 fiks.csv'   # <-- ubah jika perlu
OUTPUT_DIR = 'km_experiment_output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
# ----------------------------------

def safe_read_csv(path):
    # mencoba beberapa encoding umum bila diperlukan
    for enc in ['latin1', 'utf-8', 'cp1252']:
        try:
            df = pd.read_csv(path, sep=';', encoding=enc)
            print(f"[INFO] Berhasil membaca {path} dengan encoding={enc}")
            return df
        except Exception as e:
            print(f"[WARN] Gagal baca dengan encoding={enc}: {e}")
    raise RuntimeError("Gagal membaca file CSV. Pastikan path/format benar.")

# ---------------- 1. SELEKSI DATA (Data Selection) ----------------
print("\n=== LANGKAH 1: SELEKSI DATA (Membaca dataset) ===")
df = safe_read_csv(DATA_PATH)
print("Preview 5 baris pertama:")
print(df.head(5))
print("\nDimensi dataset (baris, kolom):", df.shape)
print("Daftar kolom:")
print(list(df.columns))

# Pastikan kolom yang dibutuhkan ada
required_cols = ['durasi_medsos', 'durasi_tidur', 'prestasi_akademik']
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Kolom diperlukan tidak ditemukan: {missing}")

# ---------------- 2. DATA CLEANING ----------------
print("\n=== LANGKAH 2: DATA CLEANING ===")

# 2.1 Mengecek missing values
print("\n>>> Missing values per kolom (sebelum cleaning):")
print(df.isna().sum())

# 2.2 Hapus duplikat (jika ada)
dup_before = df.duplicated().sum()
print(f"\n>>> Jumlah duplikat sebelum: {dup_before}")
df = df.drop_duplicates().reset_index(drop=True)
dup_after = df.duplicated().sum()
print(f">>> Jumlah duplikat setelah: {dup_after}  (dihapus {dup_before-dup_after})")

# 2.3 Standarkan nama kolom (hapus spasi ekstra)
df.columns = [c.strip() for c in df.columns]

# 2.4 Contoh nilai unik (cek inkonsistensi kategori) untuk tiga kolom fokus
print("\n>>> Contoh nilai unik (sample) untuk kolom fokus:")
for c in required_cols:
    vals = pd.Series(df[c].dropna().unique()).astype(str).head(10).tolist()
    print(f" - {c}: {vals} (total unik: {df[c].nunique()})")

# ---------------- 2.5 Parsing teks durasi -> numerik ----------------
print("\n>>> Parsing kolom durasi_medsos & durasi_tidur menjadi numerik (jam) ...")

import re
def parse_duration_text(s):
    if pd.isna(s):
        return np.nan
    st = str(s).lower().strip()
    # handle ranges like '4-6' or '4 - 6 jam'
    range_match = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)', st)
    if range_match:
        a,b = map(float, range_match.groups())
        return (a+b)/2.0
    # find first number if exists
    nums = re.findall(r'\d+\.?\d*', st)
    if nums:
        n = float(nums[0])
        # heuristik: 'kurang' -> representasikan dengan n (mis. "kurang dari 2" -> 2)
        if 'kurang' in st:
            return n
        # 'lebih' -> representasikan dengan n + margin 1
        if 'lebih' in st:
            return n + 1.0
        return n
    # mapping kata-kata umum
    if 'kurang dari' in st:
        # fallback
        return np.nan
    if 'lebih dari' in st:
        return 7.0
    return np.nan

df['durasi_medsos_num'] = df['durasi_medsos'].apply(parse_duration_text)
df['durasi_tidur_num']  = df['durasi_tidur'].apply(parse_duration_text)

print("Contoh hasil parsing (5 baris):")
print(df[['durasi_medsos','durasi_medsos_num','durasi_tidur','durasi_tidur_num']].head(10))

# ---------------- 2.6 Mapping prestasi_akademik ----------------
print("\n>>> Mengonversi prestasi_akademik ke numerik (encoding ordinal/biner) ...")
# Pilihan mapping: jika prestasi hanya Ya/Tidak -> biner; jika ada 'Baik/Cukup/Kurang' -> ordinal 3/2/1
def map_prestasi(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    # common binary
    if s in ['ya','yes','y','1','true','baik','tinggi','sangat baik','sangat tinggi']:
        return 1
    if s in ['tidak','no','n','0','false','tidak baik']:
        return 0
    # ordinal words mapping
    if 'baik' in s and 'cukup' not in s:
        return 3
    if 'cukup' in s:
        return 2
    if 'kurang' in s or 'rendah' in s:
        return 1
    # numeric fallback
    try:
        val = float(s)
        return int(val)
    except:
        return np.nan

df['prestasi_num'] = df['prestasi_akademik'].apply(map_prestasi)
print("Contoh konversi prestasi (5 baris):")
print(df[['prestasi_akademik','prestasi_num']].head(10))

# Tampilkan ringkasan missing akibat parsing
print("\n>>> Jumlah missing setelah parsing:")
print(df[['durasi_medsos_num','durasi_tidur_num','prestasi_num']].isna().sum())

# ---------------- 2.7 Menangani missing: drop atau imputasi ----------------
print("\n>>> Menangani baris yang masih missing pada kolom kunci.")
rows_before = len(df)
df_clean = df.dropna(subset=['durasi_medsos_num','durasi_tidur_num','prestasi_num']).reset_index(drop=True)
rows_after = len(df_clean)
print(f"Baris sebelum: {rows_before}, setelah drop missing: {rows_after} (dihapus {rows_before-rows_after})")

# Jika diperlukan Anda bisa mengganti strategi: imputasi median, tetapi di sini sesuai skripsi kita drop agar bersih.
# Jika ingin imputasi, ubah baris di atas dengan df.fillna(di sini).

# ---------------- 3. DATA ENCODING (sudah sebagian dilakukan) ----------------
print("\n=== LANGKAH 3: DATA ENCODING ===")
print("Kolom numerik final untuk clustering:")
print(['durasi_medsos_num','durasi_tidur_num','prestasi_num'])
print("\nContoh 10 baris akhir yang akan dipakai untuk clustering:")
print(df_clean[['durasi_medsos_num','durasi_tidur_num','prestasi_num']].head(10))

# ---------------- 4. NORMALIZATION / STANDARDIZATION ----------------
print("\n=== LANGKAH 4: NORMALIZATION / STANDARDIZATION ===")
features = ['durasi_medsos_num','durasi_tidur_num','prestasi_num']
X = df_clean[features].values.astype(float)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# ==========================================================
# TABEL HASIL NORMALISASI (SEBELUM & SESUDAH STANDARISASI)
# ==========================================================

import pandas as pd
import numpy as np

# Hitung statistik sebelum standardisasi
before_stats = pd.DataFrame({
    'Fitur': features,
    'Mean Sebelum': [np.mean(X[:, i]) for i in range(len(features))],
    'Std Sebelum': [np.std(X[:, i], ddof=0) for i in range(len(features))]
})

# Hitung statistik setelah standardisasi
after_stats = pd.DataFrame({
    'Fitur': features,
    'Mean Sesudah': [np.mean(X_scaled[:, i]) for i in range(len(features))],
    'Std Sesudah': [np.std(X_scaled[:, i], ddof=0) for i in range(len(features))]
})

# Gabungkan kedua tabel
normalization_table = before_stats.merge(after_stats, on='Fitur')

print("\n=== TABEL NORMALISASI (SEBELUM & SESUDAH STANDARDISASI) ===")
display(normalization_table)


# Print mean & std before & after
print("\n-- Statistik sebelum standardisasi (mean, std):")
for i, f in enumerate(features):
    print(f" {f}: mean={np.mean(X[:,i]):.4f}, std={np.std(X[:,i], ddof=0):.4f}")
print("\n-- Statistik setelah standardisasi (harus ~0 mean & ~1 std):")
for i, f in enumerate(features):
    print(f" {f}: mean={np.mean(X_scaled[:,i]):.4e}, std={np.std(X_scaled[:,i], ddof=0):.4f}")

# ---------------- 5. MENENTUKAN JUMLAH KLASTER OPTIMAL ----------------
print("\n=== LANGKAH 5: MENENTUKAN JUMLAH KLASTER OPTIMAL ===")
ks = list(range(2,7))
inertias = []
sil_scores = []
dbi_scores = []
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=25)
    labels_k = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels_k))
    dbi_scores.append(davies_bouldin_score(X_scaled, labels_k))
    print(f" k={k} -> inertia={km.inertia_:.4f}, silhouette={sil_scores[-1]:.4f}, DBI={dbi_scores[-1]:.4f}")

eval_df = pd.DataFrame({'k':ks,'inertia':inertias,'silhouette':sil_scores,'davies_bouldin':dbi_scores})
print("\nTabel evaluasi k (2..6):")
print(eval_df)

# Simpan tabel evaluasi
eval_df.to_csv(os.path.join(OUTPUT_DIR,'eval_k_2_6.csv'), index=False)
print(f"[INFO] Tabel evaluasi disimpan ke {os.path.join(OUTPUT_DIR,'eval_k_2_6.csv')}")

# Plot Elbow, Silhouette, DBI
plt.figure(figsize=(6,4))
plt.plot(ks, inertias, marker='o')
plt.title('Elbow: Inertia vs k')
plt.xlabel('k'); plt.ylabel('Inertia'); plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR,'elbow_inertia.png'), bbox_inches='tight')
print(f"[INFO] Plot elbow disimpan ke {os.path.join(OUTPUT_DIR,'elbow_inertia.png')}")
plt.show()

plt.figure(figsize=(6,4))
plt.plot(ks, sil_scores, marker='o')
plt.title('Silhouette Score vs k')
plt.xlabel('k'); plt.ylabel('Silhouette Score'); plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR,'silhouette_vs_k.png'), bbox_inches='tight')
print(f"[INFO] Plot silhouette disimpan ke {os.path.join(OUTPUT_DIR,'silhouette_vs_k.png')}")
plt.show()

plt.figure(figsize=(6,4))
plt.plot(ks, dbi_scores, marker='o')
plt.title('Davies-Bouldin Index vs k')
plt.xlabel('k'); plt.ylabel('DBI'); plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR,'dbi_vs_k.png'), bbox_inches='tight')
print(f"[INFO] Plot DBI disimpan ke {os.path.join(OUTPUT_DIR,'dbi_vs_k.png')}")
plt.show()

# ---------------- 6. CLUSTERING MENGGUNAKAN K-MEANS (k=3 sesuai skripsi) ----------------
print("\n=== LANGKAH 6: CLUSTERING MENGGUNAKAN K-MEANS (k=3) ===")
k_final = 3
km_final = KMeans(n_clusters=k_final, random_state=42, n_init=25)
labels_final = km_final.fit_predict(X_scaled)
df_clean['cluster'] = labels_final

# Centroids (skala terstandarisasi -> inverse transform)
centers_scaled = km_final.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)
centroid_df = pd.DataFrame(centers_original, columns=features)
centroid_df['cluster'] = range(k_final)
print("\nCentroid (rata-rata tiap klaster dalam skala asli):")
print(centroid_df)

# Jumlah anggota tiap klaster & rata2 tiap variabel
cluster_counts = df_clean['cluster'].value_counts().sort_index()
cluster_means = df_clean.groupby('cluster')[features].mean().reset_index()
cluster_summary = cluster_means.copy()
cluster_summary['count'] = cluster_counts.values
print("\nRingkasan tiap klaster (mean & count):")
print(cluster_summary)

# ---------------- 7. EVALUASI MODEL AKHIR ----------------
print("\n=== LANGKAH 7: EVALUASI MODEL AKHIR ===")
sil_final = silhouette_score(X_scaled, labels_final)
dbi_final = davies_bouldin_score(X_scaled, labels_final)
inertia_final = km_final.inertia_
print(f"Model KMeans k={k_final} -> inertia={inertia_final:.4f}, silhouette={sil_final:.4f}, DBI={dbi_final:.4f}")

final_metrics = pd.DataFrame({
    'model': [f'KMeans_k={k_final}'],
    'inertia':[inertia_final],
    'silhouette':[sil_final],
    'davies_bouldin':[dbi_final]
})
final_metrics.to_csv(os.path.join(OUTPUT_DIR,'final_metrics.csv'), index=False)
print(f"[INFO] Metrik akhir disimpan ke {os.path.join(OUTPUT_DIR,'final_metrics.csv')}")

# ---------------- 8. VISUALISASI KLASTER ----------------
print("\n=== LANGKAH 8: VISUALISASI KLASTER ===")
# 2D scatter: durasi_medsos vs durasi_tidur
plt.figure(figsize=(7,5))
for cl in sorted(df_clean['cluster'].unique()):
    mask = df_clean['cluster']==cl
    plt.scatter(df_clean.loc[mask,'durasi_medsos_num'], df_clean.loc[mask,'durasi_tidur_num'], label=f'Cluster {cl}', alpha=0.7)
plt.xlabel('Durasi Medsos (jam)'); plt.ylabel('Durasi Tidur (jam)')
plt.title('Cluster: Durasi Medsos vs Durasi Tidur')
plt.legend(); plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR,'scatter_medsos_tidur_2d.png'), bbox_inches='tight')
print(f"[INFO] Scatter 2D disimpan ke {os.path.join(OUTPUT_DIR,'scatter_medsos_tidur_2d.png')}")
plt.show()

# 3D scatter: medsos, tidur, prestasi
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
colors = ['r','g','b','y','m','c']
for idx, cl in enumerate(sorted(df_clean['cluster'].unique())):
    mask = df_clean['cluster']==cl
    ax.scatter(df_clean.loc[mask,'durasi_medsos_num'], df_clean.loc[mask,'durasi_tidur_num'], df_clean.loc[mask,'prestasi_num'],
               label=f'Cluster {cl}', alpha=0.7)
ax.set_xlabel('Durasi Medsos (jam)'); ax.set_ylabel('Durasi Tidur (jam)'); ax.set_zlabel('Prestasi (num)')
ax.set_title('3D Scatter Klaster')
ax.legend()
plt.savefig(os.path.join(OUTPUT_DIR,'scatter_3d_clusters.png'), bbox_inches='tight')
print(f"[INFO] Scatter 3D disimpan ke {os.path.join(OUTPUT_DIR,'scatter_3d_clusters.png')}")
plt.show()

# Plot centroid bar chart (rata-rata tiap fitur per klaster)
centroid_plot = centroid_df.set_index('cluster')[features]
centroid_plot.plot(kind='bar', figsize=(8,5))
plt.title('Centroid: Rata-rata tiap fitur per klaster (skala asli)')
plt.xlabel('Cluster'); plt.ylabel('Nilai rata-rata')
plt.savefig(os.path.join(OUTPUT_DIR,'centroids_bar.png'), bbox_inches='tight')
print(f"[INFO] Plot centroid disimpan ke {os.path.join(OUTPUT_DIR,'centroids_bar.png')}")
plt.show()
