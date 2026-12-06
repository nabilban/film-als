# Dokumentasi Proyek Sistem Rekomendasi Film

## Informasi proyek

**Judul kerja:** Implementasi Sistem Rekomendasi Film Menggunakan Algoritma Alternating Least Squares (ALS) pada Apache Spark MLlib

**Dataset:** MovieLens 1M dari GroupLens  
**Teknologi:** Hadoop HDFS, Apache Spark 4.3.0, Spark MLlib ALS, Docker Compose, Python API  
**Jenis rekomendasi:** Collaborative filtering berdasarkan rating eksplisit pengguna

Dokumen ini menjelaskan apa yang sudah dibuat, urutan prosesnya, hasil eksperimen, cara sistem memberikan rekomendasi, dan hal-hal yang masih menjadi keterbatasan. Screenshot disimpan relatif di `docs/screenshots/`, sehingga folder dokumentasi ini perlu dibagikan bersama file Markdown.

> Catatan: clone repository sudah dilakukan sebelum rangkaian screenshot ini dimulai. Screenshot pertama memperlihatkan direktori proyek, bukan proses menjalankan `git clone`.

## Ringkasan sistem

Pengguna memberi rating terhadap film. ALS mempelajari pola rating bersama untuk membentuk faktor laten pengguna dan film. Dari pola tersebut model memperkirakan film mana yang mungkin disukai pengguna, lalu menampilkan sepuluh film yang belum pernah diberi rating oleh pengguna itu.

```text
MovieLens 1M
    ↓
HDFS menyimpan ratings.dat dan movies.dat
    ↓
Spark membaca, memeriksa, dan menganalisis data
    ↓
Notebook memilih parameter ALS dan mengevaluasi model
    ↓
Spark MLlib melatih model final pada seluruh rating
    ↓
Model disimpan di HDFS
    ↓
API memuat model, menyiapkan rekomendasi, dan melayani permintaan
```

HDFS menyimpan dataset dan model. Saat API dimulai, Spark memuat model dan data dari HDFS, lalu menyiapkan rekomendasi untuk pengguna yang dikenal. API tidak melatih ALS ulang pada setiap permintaan. Rekomendasi saat ini disimpan dalam cache Spark di memori API, bukan di MongoDB.

## Susunan proyek

- `data/ml-1m/`: file mentah MovieLens 1M.
- `conf/hadoop/`: konfigurasi HDFS.
- `conf/spark/`: konfigurasi Spark dan pengaturan log.
- `docker/`: Dockerfile Spark serta skrip startup HDFS.
- `compose.yaml`: layanan NameNode, DataNode, Spark Master, Spark Worker, dan API rekomendasi.
- `src/01_inspect_data.py`: membaca schema, jumlah baris, dan contoh data dari HDFS.
- `src/02_check_data_quality.py`: menghitung nilai kosong, rating tidak valid, dan duplikasi.
- `src/03_analyze_data.py`: menjalankan tiga analisis dengan Spark DataFrame.
- `src/train_als.py`: melatih ALS final menggunakan parameter tetap dan menyimpan model ke HDFS.
- `src/recommendation_api.py`: memuat model dan melayani endpoint rekomendasi.
- `src/archive/`: eksperimen lama yang dipertahankan sebagai arsip, termasuk eksperimen skala data yang digunakan pada hasil di dokumen ini.
- `notebooks/01_eksperimen_rank_als_ml1m.ipynb`: eksperimen rank.
- `notebooks/02_eksperimen_regparam_als_ml1m.ipynb`: eksperimen regularisasi.
- `notebooks/03_eksperimen_maxiter_als_ml1m.ipynb`: eksperimen jumlah iterasi.
- `notebooks/04_evaluasi_final_als_ml1m.ipynb`: evaluasi akhir pada test set.

![Direktori proyek](docs/screenshots/01_struktur_proyek.png)

## Dataset

Dataset MovieLens 1M berisi tiga file utama yang digunakan dalam proses ini:

- `ratings.dat`: 1.000.209 rating, dengan kolom pengguna, film, nilai rating, dan timestamp.
- `movies.dat`: 3.883 film, dengan ID, judul, dan genre.
- `users.dat`: informasi demografis pengguna. Model ALS yang dibuat di proyek ini menggunakan rating pengguna-film; `users.dat` tidak dipakai sebagai fitur model.

File dibaca dari format delimiter `::`. Rating berada pada skala 0,5 sampai 5,0. Dataset lokal disimpan di folder `data/ml-1m/`.

![File dataset lokal](docs/screenshots/02_dataset_lokal.png)

## Environment dan penyimpanan HDFS

Docker Compose menjalankan Hadoop dan Spark. Screenshot status menunjukkan NameNode, DataNode, Spark Master, Spark Worker sehat dan API berjalan. Spark menggunakan satu worker dengan satu core, sehingga job Spark lain perlu dijalankan saat API tidak sedang memakai resource worker.

![Layanan Docker Compose](docs/screenshots/03_compose_services.png)

Dataset rating dan film diunggah ke direktori `/user/film-als/movielens` pada HDFS. Bukti listing memperlihatkan `movies.dat` dan `ratings.dat` sudah tersimpan.

![Dataset tersimpan di HDFS](docs/screenshots/04_dataset_hdfs.png)

## Inspeksi dan pemeriksaan kualitas data

Script inspeksi membaca kedua file langsung dari HDFS menggunakan Spark, menampilkan schema, menghitung jumlah baris, dan memperlihatkan lima contoh record. Hasilnya adalah 1.000.209 rating dan 3.883 film.

![Inspeksi dataset dengan Spark](docs/screenshots/05_inspeksi_spark.png)

Pemeriksaan kualitas dilakukan sebelum analisis dan training. Hasil yang terlihat pada screenshot:

- Tidak ada kolom wajib rating yang kosong.
- Tidak ada rating di luar rentang 0,5–5,0.
- Tidak ada pasangan `user_id` dan `movie_id` duplikat.
- Tidak ada ID atau judul film kosong dan tidak ada `movie_id` duplikat.
- Semua 1.000.209 rating dan 3.883 film dinyatakan valid oleh pemeriksaan tersebut.

![Hasil pemeriksaan kualitas data](docs/screenshots/06_kualitas_data.png)

## Analisis data dengan Spark

Sebelum machine learning, proyek menjalankan tiga analisis menggunakan Spark DataFrame:

1. Sepuluh film dengan jumlah rating terbanyak, dengan minimal 100 rating.
2. Rata-rata dan jumlah rating untuk setiap genre.
3. Sepuluh pengguna dengan aktivitas rating terbanyak.

Analisis ini membantu memahami isi dataset. Film yang sering dinilai belum tentu memiliki rating rata-rata tertinggi, dan jumlah rating pengguna menunjukkan tingkat aktivitas, bukan ukuran kesukaan terhadap genre tertentu.

![Tiga analisis karakteristik dataset](docs/screenshots/07_analisis_data.png)

## Eksperimen parameter ALS

Eksperimen parameter dijalankan di notebook lokal dengan PySpark. Dataset dibagi secara deterministik menjadi train, validation, dan test dengan proporsi 80/10/10. Tiga notebook pertama menggunakan validation untuk memilih parameter; test disisihkan untuk evaluasi akhir. Metrik ranking memperlakukan rating minimal 4 sebagai item relevan dan mengevaluasi daftar top-10.

Pada tuning bertahap, satu parameter diubah dalam satu eksperimen, sedangkan parameter lain dijaga tetap. Ini membuat pengaruh perubahan lebih mudah dibaca. Hasilnya adalah pilihan parameter berdasarkan NDCG@10 pada validation.

![Persiapan notebook eksperimen](docs/screenshots/08_notebook_setup.png)

### 1. Rank

Rank yang diuji adalah 5, 10, dan 20. `regParam=0.1` serta `maxIter=10` ditahan tetap. Rank 20 menghasilkan NDCG@10 tertinggi pada eksperimen ini, yaitu 0,0260.

![Hasil eksperimen rank](docs/screenshots/09_rank_results.png)

### 2. RegParam

Dengan rank 20 dan `maxIter=10`, nilai `regParam` yang diuji adalah 0,01; 0,05; 0,1; 0,2; dan 0,5. Nilai 0,05 dipilih dengan NDCG@10 sebesar 0,0261.

![Kode eksperimen regParam](docs/screenshots/10_regparam_code.png)

![Hasil eksperimen regParam](docs/screenshots/11_regparam_results.png)

### 3. MaxIter

Dengan rank 20 dan `regParam=0.05`, jumlah iterasi yang diuji adalah 5, 10, 15, dan 20. `maxIter=20` menghasilkan NDCG@10 tertinggi, yaitu 0,0300.

![Kode eksperimen maxIter](docs/screenshots/12_maxiter_code.png)

![Hasil eksperimen maxIter](docs/screenshots/13_maxiter_results.png)

Parameter final yang dipakai adalah:

| Parameter | Nilai |
| --- | ---: |
| `rank` | 20 |
| `regParam` | 0.05 |
| `maxIter` | 20 |
| `seed` | 42 |

![Parameter final pada script training](docs/screenshots/16_final_parameters.png)

## Eksperimen skala data

Eksperimen skala dijalankan pada Spark cluster melalui `src/archive/experiment_data_scale.py`. Script menggunakan parameter ALS yang sama pada setiap ukuran data: rank 20, regParam 0,05, dan maxIter 20. Data dibagi menjadi train/validation/test sekitar 80/10/10; nilai yang dilaporkan sebagai error adalah validation RMSE. Sebelum pengukuran, script melakukan warm-up dan tidak memasukkan waktu warm-up ke hasil.

| Ukuran subset | Total rating | Train | Validation | Test disisihkan | Baris validation dievaluasi | Validation RMSE | Waktu |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 250.092 | 199.941 | 25.073 | 25.078 | 25.037 | 0,9983 | 35,66 dtk |
| 50% | 500.435 | 400.265 | 50.145 | 50.025 | 50.132 | 0,9137 | 33,78 dtk |
| 100% | 1.000.209 | 800.221 | 100.199 | 99.789 | 100.184 | 0,8570 | 37,37 dtk |

Validation RMSE turun saat ukuran data naik, sehingga subset 100% memberi error terendah di eksperimen ini. Waktu pemrosesan tidak meningkat secara konsisten: ketiga pengukuran berada pada rentang sekitar 34–37 detik. Hasil ini berasal dari satu konfigurasi cluster kecil dan satu kali pengukuran per skala; hasil tersebut tidak membuktikan tren waktu untuk cluster besar atau pengulangan statistik.

![Eksperimen skala data](docs/screenshots/15_data_scale.png)

## Evaluasi akhir

Notebook evaluasi menggabungkan train dan validation (899.875 rating) untuk melatih konfigurasi terpilih, lalu mengevaluasi pada test set. Model menghasilkan prediksi rating untuk 100.318 baris test yang dapat dievaluasi.

| Metrik test | ALS | Popularitas |
| --- | ---: | ---: |
| RMSE | 0,8488 | Tidak digunakan untuk baseline ranking |
| Precision@10 | 0,0295 | 0,0893 |
| Recall@10 | 0,0332 | 0,0923 |
| NDCG@10 | 0,0326 | 0,1202 |

Baseline popularitas adalah pembanding sederhana yang menyarankan film paling sering diberi rating pada data pengembangan, sambil mengecualikan film yang sudah dinilai oleh tiap pengguna. Pada test set ini, baseline tersebut memperoleh skor ranking lebih tinggi daripada ALS. Ini adalah hasil penting untuk dibahas secara jujur; ALS tetap berfungsi menghasilkan rekomendasi personal berbasis faktor pengguna dan film, tetapi metrik ini belum menunjukkan bahwa ia mengungguli popularitas.

Hasil notebook berasal dari PySpark 4.3.0 lokal. Training produksi berikutnya dilakukan lagi pada seluruh rating di cluster; angka dari dua tahap itu memiliki tujuan berbeda dan tidak boleh dicampur.

![Evaluasi test ALS dan baseline popularitas](docs/screenshots/14_final_evaluation.png)

## Training final di cluster

Script `src/train_als.py` memakai parameter final dan melatih ulang ALS pada semua 1.000.209 rating yang tersimpan di HDFS. Model disimpan di `hdfs:///user/film-als/models/als-v1`. Penulisan model menggunakan overwrite, sehingga model dengan nama/path tersebut diganti saat training final dijalankan kembali.

![Training final dan model tersimpan di HDFS](docs/screenshots/17_cluster_training.png)

## API rekomendasi

Setelah training, container API dibuat ulang agar memuat model terbaru. API membaca model, rating, dan metadata film dari HDFS. Saat startup, API menghasilkan kandidat untuk seluruh pengguna, membuang film yang sudah diberi rating, menggabungkan judul dan genre, lalu menyimpan hasil top-10 di cache Spark.

Screenshot menunjukkan rekomendasi siap untuk 6.040 pengguna dengan total 60.400 hasil, atau sepuluh hasil per pengguna. Peringatan `jdk.incubator.vector` muncul di log, tetapi layanan tetap siap pada `http://localhost:8090`.

![Container API dibuat ulang](docs/screenshots/18_api_recreated.png)

![API siap melayani rekomendasi](docs/screenshots/19_api_ready.png)

Endpoint untuk satu pengguna:

```text
GET /recommendations?user_id=25
```

Respons berupa JSON berisi `user_id` dan daftar film dengan `movie_id`, `title`, `genres`, dan `als_score`. `als_score` adalah skor prediksi untuk mengurutkan kandidat, bukan rating aktual yang dijamin akan diberikan pengguna.

![Contoh JSON rekomendasi untuk user 25](docs/screenshots/20_recommendation_user25.png)

API juga menyediakan endpoint sampel pengguna:

```text
GET /recommendations/sample?count=10
```

Endpoint sampel tersedia dalam kode API. Screenshot yang disertakan di dokumen ini membuktikan endpoint satu pengguna; bukti visual endpoint sampel belum disertakan.

## Hal yang belum diterapkan dan batasan

- **MongoDB belum digunakan.** Penyimpanan hasil rekomendasi saat ini adalah cache Spark di memori API. MongoDB sempat dibahas sebagai pilihan tambahan; apabila diterapkan nanti, rancangannya adalah menyimpan dokumen JSON rekomendasi per pengguna dan membuat API membacanya.
- Dataset berisi rating historis, bukan profil minat lengkap. ALS mempelajari interaksi rating dan tidak menggunakan genre sebagai fitur pelatihan. Genre dipakai untuk analisis dan ditampilkan dalam respons.
- Ranking ALS pada evaluasi test berada di bawah baseline popularitas. Hasil ini perlu masuk ke pembahasan dan kesimpulan.
- Eksperimen skala mengukur 25%, 50%, dan 100% dari MovieLens 1M pada satu worker kecil. Kesimpulannya berlaku untuk skenario yang diuji; generalisasi ke cluster/data jauh lebih besar belum dilakukan.
- API menyiapkan rekomendasi semua pengguna saat startup. Model dan data tetap dibaca dari HDFS, sedangkan cache rekomendasi berada di memori proses API.
- Beberapa judul film dapat menampilkan karakter encoding yang kurang rapi, sesuai metadata sumber pada respons API.

## Urutan screenshot untuk presentasi

1. Struktur direktori proyek dan isi dataset lokal.
2. Docker Compose sehat dan file rating/film terlihat di HDFS.
3. Inspeksi schema, jumlah baris, pemeriksaan kualitas, dan tiga analisis Spark.
4. Notebook rank, regParam, maxIter, eksperimen skala, lalu evaluasi akhir.
5. Parameter final, training ALS pada cluster, API siap, dan contoh JSON user 25.

Saat menjelaskan, bedakan eksperimen notebook (tuning dan evaluasi) dengan training final cluster (melatih model deployment pada seluruh data). Eksperimen skala pada screenshot dilakukan dengan Spark di cluster melalui script arsip.

## Struktur paper mengikuti template IJADIS

Struktur isi utama yang cocok untuk paper ini:

1. **Pendahuluan:** latar belakang rekomendasi film, masalah, penelitian terkait, tujuan, dan kontribusi.
2. **Metode Penelitian:** dataset dan sumber, alur HDFS–Spark, pemeriksaan dan analisis data, ALS, rancangan eksperimen, pembagian data, metrik, dan rancangan API.
3. **Hasil dan Pembahasan:** karakteristik dataset, hasil tiga analisis, tuning parameter, eksperimen skala, evaluasi test, hasil rekomendasi, interpretasi baseline, dan keterbatasan.
4. **Kesimpulan:** jawaban tujuan, kontribusi, keterbatasan, dan peluang pengembangan.

Tambahkan abstrak 100–200 kata, kata kunci, informasi penulis, ucapan terima kasih jika relevan, konflik kepentingan, ketersediaan data, kontribusi penulis, dan daftar pustaka sesuai template. Template menyebut naskah maksimal 12 halaman, referensi IEEE, minimal 25 referensi, dan batas sitasi diri maksimal 20%; periksa kembali ketentuan template sebelum pengumpulan.

## Referensi dan sumber data

- MovieLens 1M: dokumentasi sumber terdapat pada `data/ml-1m/README` dan situs GroupLens, <https://grouplens.org/datasets/movielens/1m/>.
- Apache Spark: dokumentasi resmi, <https://spark.apache.org/docs/latest/>.
- Panduan proyek akhir Big Data dan Template Journal IJADIS 2026 menjadi acuan struktur serta bukti implementasi.

