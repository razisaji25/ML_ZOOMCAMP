# Homework 8 — Straight vs Curly Hair (PyTorch, CPU)

Soal: [homework.md](homework.md). Jawaban dihasilkan oleh [scripts/hw08.py](scripts/hw08.py).

## Cara menjalankan

```bash
cd homework
mkdir data && cd data
curl -L -o data.zip https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip
sha256sum data.zip      # harus 9e53453e...e7d67
unzip -q data.zip && cd ..
../lesson/.venv/Scripts/python.exe scripts/hw08.py     # ±12 menit di CPU
```

Keluaran: `outputs/history_baseline.json`, `outputs/history_augmented.json`, `outputs/hw08.log`.

## Hasil (run di PC ini)

Lingkungan: Windows 11, i7-11390H (CPU), Python venv, **torch 2.15.0+cpu / torchvision 0.29.2+cpu / numpy 2.4.6 / Pillow 13.0.0**
(rujukan soal: torch 2.9.0, numpy 2.3.3, Pillow 11.3.0, jadi versi berbeda).

| Soal | Jawaban | Catatan |
|---|---|---|
| Q1 | `nn.BCEWithLogitsLoss()` | model keluar 1 logit |
| Q2 | **20073473** | dihitung dari `sum(p.numel())` |
| Q3 | **0,81** | median train_accuracy baseline |
| Q4 | **0,136** | std populasi train_loss baseline |
| Q5 | **0,588** | rata-rata evaluation_loss augmented |
| Q6 | **0,70** | rata-rata 5 evaluation_accuracy terakhir augmented (0,6955 sebelum pembulatan) |

## Cara membaca

- Baseline overfit: train accuracy naik ke 0,95 sedangkan eval accuracy tetap ±0,66–0,72 dan eval loss naik ke 0,88 di epoch 10.
- Augmentasi menahan overfit (train accuracy 0,75, eval loss turun ke ±0,54–0,61), tetapi akurasi eval hanya naik tipis (±0,70). Dengan 201 gambar eval, satu gambar = 0,5 poin persen dan selisih antar-epoch beberapa poin masih noise.
- Satu seed, satu run. Q3–Q6 bisa bergeser sedikit di versi torch lain, itulah alasan soal memberi toleransi.
