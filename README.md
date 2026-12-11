# DermaCNN — Single UI, Modular Backend

Seluruh UI Streamlit berada di `app.py`. Backend dipisahkan di dalam `modules/`.

## Struktur

```text
app.py
modules/
  dataset.py                 # Dataset preprocessing yang dipakai UI awal (MEL/NV/BKL)
  metadata.py
  preprocessing/             # Satu file untuk setiap metode preprocessing
    common.py
    filtering.py
    segmentation.py
    enhancement.py
    hair_detection.py
    hair_removal.py
    grayscale.py
  training/                  # Dataset ISIC 2018 MEL/NV/BCC dan CNN
    dataset_loader.py
    train.py
  evaluation/
    metrics.py
data/ISIC2018/
  ISIC2018_Task3_Training_GroundTruth.csv
  Training_Input/            # Seluruh citra training ISIC 2018
models/
```

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset preprocessing (dipertahankan)

Dataset kecil di `dataset/` tetap digunakan oleh menu Home, Dataset, Filtering, Segmentation, Enhancement, Hair Removal, dan Grayscale. Loader awal tetap menggunakan kelas MEL/NV/BKL.

## Dataset training ISIC 2018 (terpisah)

Letakkan file Ground Truth `ISIC2018_Task3_Training_GroundTruth.csv` di `data/ISIC2018/` dan seluruh gambar training di `data/ISIC2018/Training_Input/`. Loader training hanya mengambil kelas MEL, NV, BCC, lalu mencocokkan ID pada CSV dengan file gambar yang benar-benar tersedia.

Training menggunakan split stratified 70% train, 15% validation, 15% test. Arsitektur CNN Conv2D dari project awal dipertahankan. File gambar dibaca bertahap dengan `tf.data` agar tidak memuat seluruh citra ke RAM sekaligus.

## Catatan penelitian

Jangan menganggap angka metrik sebagai hasil sebelum training selesai. Evaluasi dihitung dari test set yang tidak dipakai saat training. Untuk pelaporan ilmiah, simpan seed, konfigurasi, versi library, dan checkpoint model. Dataset contoh dalam repository tidak cukup untuk training/evaluasi penelitian.
