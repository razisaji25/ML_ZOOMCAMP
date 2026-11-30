# Modul 7 — Neural Network dan Deep Learning (versi PC tanpa GPU)

Ringkasan belajar yang bisa **dijalankan langsung di PC Anda**, berdasarkan modul `08-deep-learning` ML Zoomcamp (commit `da53bea`, salinannya di folder `../clone`). Materi aslinya ditulis untuk GPU dan Keras 2. Di sini semua kode sudah disesuaikan dengan TensorFlow 2.21 / Keras 3 dan **diuji di PC Anda**. Semua angka adalah hasil nyata dari mesin Anda, bukan salinan dari video.

**Spesifikasi PC yang dipakai untuk uji:**

| Komponen | Spesifikasi |
|---|---|
| OS | Windows 11 Home Single Language |
| CPU | Intel Core i7-11390H, 4 core / 8 thread |
| RAM | 15,7 GB (±4,9 GB bebas saat uji 299 px) |
| GPU | Intel Iris Xe, tanpa NVIDIA/CUDA, jadi semua latihan berjalan di **CPU** |
| Perangkat lunak | Python venv, TensorFlow 2.21.0, Keras 3.15.1 (PyTorch CPU opsional untuk lesson 14) |

Detail dampak tiap komponen ada di bagian 2.

English version: [MODULE_07_DEEP_LEARNING_EN.md](MODULE_07_DEEP_LEARNING_EN.md)

---

## 1. Ringkasan satu halaman

| Hal | Hasil |
|---|---|
| Masalah | Klasifikasi 10 jenis pakaian dari foto (dress, hat, longsleeve, outwear, pants, shirt, shoes, shorts, skirt, t-shirt) |
| Data | 3.068 train / 341 validation / 372 test, total 3.781 gambar |
| Cara | *Transfer learning*: Xception hasil latihan ImageNet dibekukan, kita hanya melatih lapisan dense di atasnya |
| Hasil terbaik di PC ini | **val 0,909, test 0,903** (model 299×299) |
| Pembanding di materi asli | val 0,903, test 0,898 (di GPU, dengan augmentasi) |
| Kuncinya di CPU | Hitung vektor gambar **sekali**, simpan, lalu latih head berkali-kali dalam hitungan detik |
| PyTorch (MobileNetV2, 224 px) | **test 0,868**, seluruhnya selesai dalam ±2–3 menit (perkiraan dari log) |

Pelajaran terpenting, dengan urutan manfaatnya untuk Anda:

1. Pakai **model pretrained** dan latih hanya bagian atasnya. Inilah alasan 3.068 gambar sudah cukup untuk akurasi ±90%.
2. Di CPU, **cache fitur** adalah pembeda antara "1 jam per percobaan" dan "7 detik per percobaan".
3. Validation set 341 gambar itu kecil. **Selisih di bawah ±2% adalah noise**, bukan bukti.

---

## 2. PC Anda dan artinya

| Komponen | Spesifikasi | Dampaknya |
|---|---|---|
| CPU | Intel i7-11390H, 4 core / 8 thread | Semua latihan di CPU |
| RAM | 15,7 GB | Cukup, tetapi 299 px dengan batch 32 pernah gagal (lihat bagian 9) |
| GPU | Intel Iris Xe (tanpa NVIDIA) | **Tidak ada CUDA.** TensorFlow di Windows asli memang tidak mendukung GPU sejak versi 2.11, jadi peringatan "GPU support is not available on native Windows" di log itu normal |
| Disk | C: ±39 GB bebas | venv ±2,3 GB, cache 38 MB, dataset 110 MB |

Konsekuensinya: **kita tidak mengikuti materi mentah-mentah.** Perbandingan kecepatan nyata di PC Anda:

| Model & ukuran | Waktu forward 32 gambar | Perkiraan 1 epoch (3.068 gambar) |
|---|---|---|
| Xception 150×150 | 0,99 dtk | ±1,6 menit |
| MobileNetV2 224×224 | 0,61 dtk | ±1,0 menit |
| Xception 299×299 | 4,03 dtk | ±6,4 menit, jadi **50 epoch = 5+ jam** |

Materi asli melatih 4 learning rate × 10 epoch, lalu 3 ukuran layer, 4 dropout × 30 epoch, dan model 299 px × 50 epoch. Di CPU itu berarti berhari-hari. Solusinya dijelaskan di lesson 5.

---

## 3. Setup (sekali saja)

Semua perintah dari folder `07_Deep_Learning/lesson`.

```powershell
# 1. environment Python 3.11 dengan uv
uv venv --python 3.11 .venv

# 2. TensorFlow + alat bantu (±10 menit, ±2 GB)
uv pip install -p .venv tensorflow matplotlib pillow numpy

# 3. (opsional) PyTorch versi CPU, untuk lesson 14 (±3 menit)
uv pip install -p .venv torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. dataset (110 MB)
git clone --depth 1 https://github.com/alexeygrigorev/clothing-dataset-small.git data/clothing-dataset-small
```

Versi yang terpasang dan teruji: Python 3.11, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6, Pillow 13.0.0, torch 2.15.0+cpu, torchvision 0.29.2+cpu.

Menjalankan skrip (bukan notebook, supaya bisa dijalankan di latar):

```powershell
.venv\Scripts\python.exe scripts\s01_cek_dataset.py
```

Struktur folder:

```text
lesson/
  scripts/   common.py + s01 ... s14 (satu skrip per lesson)
  data/      clothing-dataset-small (tidak masuk git)
  cache/     fitur Xception hasil ekstraksi (.npz)
  outputs/   grafik .png, log, model hasil latihan
```

---

## 4. Apa yang berbeda dari materi asli

### 4a. Karena Keras 3 (kode materi asli akan error)

| Materi asli (Keras 2) | Di PC ini (Keras 3) |
|---|---|
| `ImageDataGenerator(...).flow_from_directory(...)` | **Sudah dihapus.** Pakai `keras.utils.image_dataset_from_directory(...)` |
| `ImageDataGenerator(rotation_range=..., zoom_range=...)` | Layer `RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation` |
| `from tensorflow.keras.preprocessing.image import load_img` | `from keras.utils import load_img` |
| `model.save_weights('x.h5', save_format='h5')` | `model.save('x.keras')` (format `.keras`) |
| `ModelCheckpoint('x_{epoch:02d}_{val_accuracy:.3f}.h5')` | Nama file berakhiran `.keras`, templatenya sama |
| `keras.models.load_model('x.h5')` | `keras.models.load_model('x.keras')` |

### 4b. Karena CPU

| Materi asli (GPU) | Di PC ini | Mengapa |
|---|---|---|
| Latih model utuh tiap percobaan | Hitung vektor 2048 angka **sekali**, latih head dari cache | Base dibekukan, jadi vektor tiap gambar tidak berubah |
| Model 299 px dengan augmentasi, 50 epoch | 299 px dari cache, **tanpa augmentasi** | Augmentasi harus dihitung ulang tiap epoch, jadi cache tidak bisa dipakai |
| Batch 32 pada 299 px | Batch **8** saat ekstraksi 299 px | Batch 32 membuat memori habis |
| Validation di-augmentasi (bug di video) | Validation **tidak** di-augmentasi | Sesuai koreksi di teks materi |

Cache tidak mengubah hasil. Buktinya ada di lesson 5.

---

## 5. Lesson 1 — Fashion classification

**Gambaran.** Sebuah situs jual-beli: penjual mengunggah foto kaos, layanan di belakang memprediksi kategori "t-shirt", dan penjual tinggal menekan *publish*. Itu lebih cepat daripada memilih kategori manual.

**Dari tabel ke gambar.** Di modul sebelumnya data berupa tabel (CSV). Sekarang inputnya gambar, dan model yang cocok adalah *convolutional neural network* (CNN).

**Data** (`s01_cek_dataset.py`):

| Kelas | Train | Validation | Test |
|---|--:|--:|--:|
| dress | 241 | 32 | 15 |
| hat | 123 | 14 | 12 |
| longsleeve | 455 | 49 | 72 |
| outwear | 184 | 24 | 38 |
| pants | 468 | 49 | 42 |
| shirt | 290 | 29 | 26 |
| shoes | 198 | 26 | 73 |
| shorts | 202 | 25 | 30 |
| skirt | 112 | 12 | 12 |
| t-shirt | 795 | 81 | 52 |
| **Total** | **3.068** | **341** | **372** |

**Dua hal yang perlu Anda perhatikan dari tabel ini:**

- **Kelasnya tidak seimbang.** Di validation, t-shirt = 81 dari 341 gambar (23,8%). Model yang selalu menjawab "t-shirt" sudah mendapat akurasi ±24%. Jadi 24% adalah garis dasar, bukan 10%.
- **Test tidak mirip validation.** Shoes: 26 gambar di validation tetapi 73 di test. Skor test bisa berbeda dari validation karena komposisinya berbeda, bukan hanya karena overfit.

---

## 6. Lesson 2 — TensorFlow dan Keras: gambar sebagai angka

Keras adalah lapisan di atas TensorFlow yang membuat model lebih mudah dibuat, dilatih, dan dipakai. Sejak TensorFlow 2.0, Keras menjadi bagian dari TensorFlow.

```python
from keras.utils import load_img
import numpy as np

img = load_img(path, target_size=(150, 150))     # PIL image, diubah ukurannya
x = np.array(img)
print(x.shape, x.dtype)                          # (150, 150, 3) uint8
```

Hasil (`s02_load_image.py`):

```text
ukuran asli (lebar, tinggi): (400, 534)
shape: (150, 150, 3) | dtype: uint8 | min/max: 0 255
satu piksel (R, G, B): [145 145 137]
ukuran memori: 67500 byte = 150 x 150 x 3
```

- Gambar = array 3 dimensi: **tinggi × lebar × 3 kanal (R, G, B)**.
- Tiap angka 0–255 (`uint8`: *unsigned* 8 bit = 1 byte).
- Jaringan butuh ukuran tetap. Ukuran umum: 299, 224, atau 150. Gambar kecil dilatih lebih cepat. Ukuran 299 piksel ≈ 4× lebih banyak piksel daripada 150, jadi ±4× lebih lambat.

---

## 7. Lesson 3 — Model pretrained (Xception + ImageNet)

**ImageNet**: 1.000 kelas objek, sekitar 1,3 juta gambar latih. Perusahaan dan universitas besar melatih arsitektur (Xception, VGG, ResNet, MobileNet...) dengan data ini dan membagikan bobotnya. Xception dipilih karena kecil, akurat, dan cukup cepat.

```python
from keras.applications.xception import Xception, preprocess_input, decode_predictions
model = Xception(weights="imagenet", input_shape=(299, 299, 3))   # unduh ±92 MB, sekali
X = np.array([x])                       # shape (1, 299, 299, 3): batch berisi 1 gambar
X = preprocess_input(X.astype("float32"))
pred = model.predict(X)                 # shape (1, 1000)
decode_predictions(pred, top=5)
```

Hasil (`s03_pretrained.py`), pada satu foto kaos dari dataset:

| | Prediksi teratas |
|---|---|
| **Tanpa** `preprocess_input` | `mixing_bowl 0,986` (ngawur) |
| **Dengan** `preprocess_input` | `jersey 0,888`, lalu maillot, torch, apron, sleeping_bag |

Pelajaran:

- Model harus menerima input **dengan preprocessing yang sama persis** seperti saat dilatih. Untuk Xception, piksel 0–255 diubah ke −1…+1. Lupa tahap ini = prediksi ngawur tanpa pesan error.
- `jersey` hampir benar, tetapi ImageNet **tidak punya kelas t-shirt**. Ini alasan kita tidak bisa memakainya mentah, dan kita melatih ulang bagian atasnya (lesson 5).
- Parameter model penuh: 22.910.480.

---

## 8. Lesson 4 — Cara kerja CNN (teori yang dipakai di praktik)

Model terdiri dari dua jenis lapisan:

**Lapisan konvolusi** berisi *filter* kecil (misal 5×5) yang digeser di atas gambar. Di tiap posisi dihitung seberapa mirip filter dengan potongan gambar itu. Hasilnya satu **feature map** per filter.

- Lapisan 1 belajar pola sederhana (garis, tepi), lapisan 2 menggabungkannya (sudut, lingkaran), lapisan 3 membentuk bagian (lengan baju). Filter ini **dipelajari otomatis**, bukan kita yang menentukan.
- Hasil akhir lapisan konvolusi diringkas menjadi **vektor** (untuk Xception: 2.048 angka). Vektor ini adalah "representasi" gambar.

**Lapisan dense** mengubah vektor itu menjadi prediksi.

- Untuk 2 kelas: regresi logistik dengan *sigmoid*. Untuk banyak kelas: beberapa regresi logistik sekaligus dengan *softmax*.
- Lapisan dense = **perkalian matriks** `W · x`. Disebut "dense" karena setiap input terhubung ke setiap output.

**Pooling** memperkecil feature map supaya parameter lebih sedikit. Pada model kita dipakai *global average pooling*: tiap feature map (misal 5×5) dirata-ratakan menjadi **satu angka**. Dari 5×5×2.048 menjadi 2.048.

Alur lengkap untuk kasus kita:

```text
gambar → [lapisan konvolusi Xception] → vektor 2048 → [dense] → 10 skor
```

Untuk teori lebih dalam, materi menyarankan CS231n dan CNN Explainer.

---

## 9. Lesson 5 — Transfer learning (inti modul ini)

**Ide.** Lapisan konvolusi Xception sudah pintar mengubah gambar apa saja menjadi vektor (butuh jutaan gambar untuk melatihnya). Lapisan dense bawaannya khusus untuk 1.000 kelas ImageNet. Maka:

1. **Pertahankan** lapisan konvolusi (dibekukan).
2. **Buang** dense bawaan, latih dense sendiri untuk 10 kelas pakaian.

### Model di Keras

```python
base_model = keras.applications.Xception(weights="imagenet", include_top=False,
                                         input_shape=(150, 150, 3))
base_model.trainable = False                       # bekukan

inputs  = keras.Input(shape=(150, 150, 3))
base    = base_model(inputs, training=False)       # training=False penting!
vectors = keras.layers.GlobalAveragePooling2D()(base)
outputs = keras.layers.Dense(10)(vectors)          # 10 skor (logits)
model   = keras.Model(inputs, outputs)
```

- `include_top=False` = tanpa dense bawaan.
- `training=False` mencegah lapisan tertentu di base berubah perilaku saat latihan. Tanpa ini, akurasi di materi sempat jelek.
- `Dense(10)` tanpa `softmax` berarti keluaran berupa **logits** (skor mentah), bukan probabilitas.

### Optimizer dan loss

```python
optimizer = keras.optimizers.Adam(learning_rate=0.01)
loss      = keras.losses.CategoricalCrossentropy(from_logits=True)
model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
```

- **Adam**: optimizer yang dianjurkan sebagai default. Parameter terpenting: *learning rate*.
- **CategoricalCrossentropy**: loss untuk klasifikasi banyak kelas (biner: binary cross-entropy; regresi: MSE).
- `from_logits=True` artinya "keluaran belum melewati softmax, hitung softmax di dalam loss" (lebih stabil secara numerik).
- **Epoch** = satu putaran penuh melalui seluruh data. 3.068 gambar / 32 per batch = 96 langkah per epoch.

### Trik CPU: cache fitur

Karena base dibekukan, vektor 2.048 angka milik setiap gambar **tidak pernah berubah** selama latihan. Jadi kita hitung sekali, simpan, dan melatih head dari angka-angka itu.

```python
Xtr, ytr = extract_features("train", 150)          # sekali: 182 dtk
Xva, yva = extract_features("validation", 150)     # sekali: 22 dtk
model = make_head(learning_rate=0.01)              # hanya Dense(10) di atas vektor
model.fit(Xtr, onehot(ytr), epochs=10, batch_size=32, validation_data=(Xva, onehot(yva)))
```

| | Latih model utuh | Dengan cache fitur |
|---|---|---|
| 10 epoch di PC ini | ±16 menit | **7,1 detik** |
| Ekstraksi fitur (sekali) | — | 210 detik |

**Bukti bahwa hasilnya setara:** saya merakit model utuh (gambar → Xception → head) dan membandingkan logitnya dengan jalur cache pada 32 gambar yang sama. Selisih maksimum: **0,0000191** (≈ pembulatan floating point). Keduanya melakukan perhitungan yang sama.

Hasil `s05_transfer_learning.py` (lr = 0,01, 10 epoch, tanpa tuning):

| | Nilai |
|---|---|
| train accuracy akhir | 0,960 |
| val accuracy akhir | 0,771 |
| val accuracy terbaik | 0,783 |

Materi asli melaporkan ±0,80. Angka kita 0,77–0,78: selisihnya masih dalam noise (lihat bagian 16). Train mendekati 0,96 sedangkan val ±0,77 = tanda awal **overfit**.

---

## 10. Lesson 6 — Menyetel learning rate

**Analogi buku.** Learning rate = seberapa cepat Anda membaca:
- Terlalu cepat (1 buku/hari): banyak yang dibaca, tetapi dangkal, hasil di ujian (validation) buruk.
- Terlalu lambat (1 buku/tahun): paham, tetapi tidak maju-maju.
- Sedang: cukup belajar *dan* bisa diterapkan.

Percobaan (`s06_learning_rate.py`, 10 epoch tiap nilai, head Dense(10)):

| learning rate | train akhir | val akhir | val terbaik | epoch terbaik | gap (train − val) |
|--:|--:|--:|--:|--:|--:|
| 0,0001 | 0,781 | 0,795 | 0,795 | 10 | −0,013 |
| **0,001** | 0,953 | **0,818** | 0,827 | 6 | 0,135 |
| 0,01 | 0,934 | 0,730 | 0,786 | 7 | 0,203 |
| 0,1 | 0,911 | 0,754 | 0,783 | 7 | 0,157 |

Cara membaca:

- **0,0001**: terlalu lambat. Train hanya 0,78 setelah 10 epoch (*underfit*).
- **0,01 dan 0,1**: train tinggi, val anjlok, dan gap lebar = lebih *overfit* dan val naik-turun.
- **0,001**: val akhir tertinggi dan paling stabil, dan inilah nilai yang dipilih materi asli juga.

Grafik: `outputs/06_lr_val.png`, `outputs/06_lr_train.png`.

> Catatan jujur: ini satu *seed* dan validation hanya 341 gambar. Pemenang jelas hanya untuk kasus ekstrem (0,0001 terlalu lambat). Perbedaan 0,001 dengan 0,01 di val terbaik (0,827 vs 0,786) sekitar 14 gambar atau ±2 galat baku: indikatif tetapi belum pasti.

---

## 11. Lesson 7 — Checkpointing

Val accuracy naik-turun antar epoch, dan model di epoch terakhir belum tentu yang terbaik. **Checkpoint** menyimpan model hanya saat val accuracy membaik.

```python
checkpoint = keras.callbacks.ModelCheckpoint(
    "outputs/head_v1_{epoch:02d}_{val_accuracy:.3f}.keras",
    save_best_only=True,
    monitor="val_accuracy",
    mode="max",                  # accuracy: makin besar makin baik. Untuk loss: pakai "min"
)
model.fit(..., callbacks=[checkpoint])
```

- Nama file berisi nomor epoch dan nilainya: `head_v1_06_0.827.keras`.
- `save_best_only=True` → file baru hanya ketika ada perbaikan.

Hasil (`s07_checkpoint.py`, lr = 0,001):

```text
val_accuracy per epoch: [0.762, 0.795, 0.815, 0.815, 0.818, 0.827, 0.824, 0.821, 0.818, 0.818]
file tersimpan: head_v1_01_0.762, 02_0.795, 03_0.815, 05_0.818, 06_0.827
muat kembali head_v1_06_0.827.keras: val_accuracy = 0.827
```

Epoch 4 (0,815) tidak menghasilkan file karena tidak lebih baik dari epoch 3 (0,815). Epoch 7–10 juga tidak. Model terbaik ada di epoch 6, bukan epoch 10.

Callback = kode yang dipanggil Keras di akhir setiap epoch. Dengan cara yang sama bekerja riwayat (`history`) dan *early stopping*.

---

## 12. Lesson 8 — Menambah layer dalam (inner dense layer)

Antara vektor dan output bisa ditambah dense layer dengan **aktivasi ReLU** (`f(x) = max(0, x)`). Tanpa aktivasi non-linear, menumpuk beberapa dense layer sama saja dengan satu layer.

```python
inner   = keras.layers.Dense(size_inner, activation="relu")(vectors)
outputs = keras.layers.Dense(10)(inner)
```

Hasil (`s08_inner_layer.py`, lr = 0,001, 10 epoch):

| inner layer | parameter head | val terbaik | val akhir | gap |
|---|--:|--:|--:|--:|
| tanpa | 20.490 | 0,827 | 0,818 | 0,135 |
| 10 | 20.600 | 0,783 | 0,783 | 0,133 |
| 100 | 205.910 | 0,804 | 0,783 | 0,202 |
| 1000 | 2.059.010 | 0,795 | 0,783 | 0,207 |

Kesimpulan yang sama dengan materi asli: **layer yang lebih besar tidak jelas lebih baik.** Di run ini versi tanpa inner layer malah paling tinggi. Aturan praktis: jika model lebih kompleks tidak menang, pilih yang lebih sederhana. Materi tetap memakai `size_inner=100` untuk percobaan berikutnya supaya bisa mencoba regularisasi.

---

## 13. Lesson 9 — Regularisasi dan dropout

Model bisa menghafal detail (misalnya sebuah logo di kaos) alih-alih bentuk umum. **Dropout** menonaktifkan sebagian neuron secara acak di setiap langkah latihan, sehingga model tidak bisa bergantung pada satu detail.

```python
inner = keras.layers.Dense(100, activation="relu")(vectors)
drop  = keras.layers.Dropout(droprate)(inner)
outputs = keras.layers.Dense(10)(drop)
```

- `droprate=0,5` → 50% neuron dimatikan tiap langkah (hanya saat latihan, tidak saat prediksi).
- Dropout memperlambat belajar, jadi latih lebih lama: **30 epoch**.

Hasil (`s09_dropout.py`, inner = 100, lr = 0,001, 30 epoch):

| droprate | train akhir | val akhir | val terbaik (epoch) | rata-rata val 10 epoch terakhir | gap |
|--:|--:|--:|--:|--:|--:|
| 0,0 | 0,999 | 0,812 | 0,812 (24) | 0,810 | 0,187 |
| 0,2 | 0,997 | 0,821 | 0,830 (6) | 0,804 | 0,176 |
| 0,5 | 0,964 | 0,812 | 0,833 (7) | 0,809 | 0,152 |
| 0,8 | 0,739 | 0,818 | 0,827 (28) | 0,811 | −0,079 |

Yang dapat dipastikan:

- Dropout **menurunkan train accuracy** (0,999 → 0,739 pada 0,8). Itu efek regularisasi yang diharapkan.
- Tanpa dropout, train mencapai ±100% (menghafal).

Yang **tidak** dapat dipastikan:

- **Val accuracy hampir sama di semua droprate (0,81–0,83).** Perbedaannya jauh di bawah noise. Materi asli memilih 0,2 dan di PC ini tidak ada bukti yang menolaknya, tetapi data ini juga tidak membuktikan bahwa 0,2 lebih baik daripada 0,0 atau 0,5.
- Lonjakan val tertinggi di epoch 6–7 mudah dibaca sebagai "tren". Padahal itu fluktuasi acak.

Alasan 0,2 tetap pilihan yang wajar: nilai kecil, tidak membahayakan, dan melawan overfit dengan murah. Jangan menyetel 0,8: terlalu agresif.

---

## 14. Lesson 10 — Data augmentation

Augmentasi membuat variasi baru dari gambar yang ada (balik, putar, geser, zoom), sehingga model tidak pernah melihat gambar yang persis sama dua kali.

```python
augment = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(10 / 360),        # ±10°
    keras.layers.RandomZoom(0.1),                 # ±10%
    keras.layers.RandomTranslation(0.05, 0.05),   # ±5%
])
train_ds = make_ds("train", 150, xception_preprocess, shuffle=True, augment=augment)
val_ds   = make_ds("validation", 150, xception_preprocess, shuffle=False)   # TANPA augmentasi
```

Aturan emas: **augmentasi hanya untuk data latih**, validation harus tetap sama agar skor antar epoch bisa dibandingkan. (Video asli tidak sengaja mengaugmentasi validation, dan teks materi mengakuinya sebagai bug.)

Karena augmentasi harus dihitung ulang tiap epoch, **cache tidak bisa dipakai** di sini. Model utuh dilatih di CPU: ±100 detik per epoch, **16,5 menit** untuk 10 epoch (`s10_augmentation.py`, inner = 100, dropout = 0,2, lr = 0,001).

| | train akhir | val akhir | val terbaik | gap |
|---|--:|--:|--:|--:|
| tanpa augmentasi | 0,972 | 0,804 | 0,830 | 0,168 |
| dengan augmentasi | 0,876 | 0,809 | 0,818 | 0,067 |

Bacalah dengan hati-hati:

- Augmentasi **mengecilkan gap overfit** dari 0,168 menjadi 0,067 (model tidak menghafal lagi).
- Tetapi **val accuracy tidak naik** (0,804 vs 0,809, sama saja). Hal yang sama terjadi di materi asli ("augmentasi tidak banyak membantu di percobaan ini").
- Augmentasi biasanya butuh latihan lebih lama (materi memakai 50 epoch). Di sini hanya 10 epoch, jadi kesimpulannya belum final.

Contoh gambar hasil augmentasi: `outputs/10_contoh_augmentasi.png`.

**Cara memilih augmentasi:** pakai logika. Jika di dunia nyata tidak pernah ada gambar terbalik, jangan pakai flip vertikal. Perlakukan augmentasi sebagai hyperparameter: coba 10–20 epoch dan bandingkan. "Menyetel neural network lebih seni daripada sains."

---

## 15. Lesson 11 — Model besar 299×299

Selama eksperimen kita memakai gambar 150 px karena ±4× lebih cepat. Setelah parameter dipilih (learning rate kecil, inner = 100, dropout = 0,2), saatnya input penuh 299×299 dengan **learning rate 0,0005** (0,001 membuat val terlalu naik-turun di materi).

Di CPU Anda satu epoch penuh Xception 299 px ±6,5 menit, jadi 50 epoch lebih dari 5 jam. Solusi (`s11_large_model_299.py`): cache fitur 299 px sekali, lalu latih head.

| Langkah | Waktu |
|---|---|
| Ekstraksi fitur train 299 px (3.068 gambar) | 529 dtk |
| validation (341) | 61 dtk |
| test (372) | 65 dtk |
| **Total ekstraksi (sekali)** | **11,0 menit** |
| Latih head 50 epoch | **26 detik** |

Hasil:

| | Nilai |
|---|---|
| train akhir | 0,998 |
| val akhir | 0,906 |
| **val terbaik** | **0,909** (epoch 23) |
| **test accuracy** (372 gambar, checkpoint terbaik) | **0,903** (loss 0,336) |

Jejak checkpoint: `head_299_01_0.836 → 02_0.859 → 03_0.883 → 08_0.891 → 10_0.897 → 14_0.900 → 17_0.903 → 23_0.909`.

Perbandingan dengan materi asli: val 0,903 / test 0,898. Hasil Anda sedikit lebih tinggi, tetapi dengan test 372 gambar, 0,005 itu kurang dari 2 gambar. Pada dasarnya **setara**, dicapai tanpa GPU dan tanpa augmentasi.

Perlu diketahui: tanpa augmentasi, train mencapai 0,998 sedangkan val 0,91. Ada ruang perbaikan lewat augmentasi, tetapi biayanya berjam-jam di CPU. Itu pertukaran yang disengaja.

Pelajaran penting: **model lebih besar (299 vs 150 px) menaikkan val dari ±0,82 menjadi ±0,91.** Perbedaan 9 poin ini jauh di atas noise, tidak seperti hampir semua tuning hyperparameter sebelumnya.

---

## 16. Lesson 12 — Memakai model

`s12_using_model.py` merakit model utuh dari head terbaik dan Xception, menyimpannya sebagai satu file, memuat ulang, lalu menguji.

```python
head  = keras.models.load_model("head_299_23_0.909.keras", compile=False)
base  = xception_base(299)
model = keras.Model(inputs, head(base(inputs, training=False)))
model.save("clothing_xception_299.keras", include_optimizer=False)      # ±85 MB

# muat ulang seperti di notebook baru
model = keras.models.load_model("clothing_xception_299.keras", compile=False)
model.compile(loss=keras.losses.CategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.evaluate(test_ds)
```

Hasil:

| | Nilai |
|---|---|
| Test accuracy (model utuh, 372 gambar) | **0,9032**, loss 0,3362, 38–51 detik |
| Test accuracy dari cache (lesson 11) | 0,903, loss 0,336 |

Dua jalur memberi angka sama persis, jadi model utuh yang dimuat ulang bekerja benar. Val 0,909 vs test 0,903 yang dekat berarti **tidak ada tanda overfit terhadap validation**.

Prediksi satu foto celana:

| kelas | logit | probabilitas |
|---|--:|--:|
| **pants** | **12,60** | **1,000** |
| shorts | 3,46 | 0,000 |
| dress | 0,30 | 0,000 |
| lainnya | negatif | 0,000 |

- Output model adalah **logits** (skor mentah), bukan probabilitas. Untuk probabilitas, terapkan softmax sendiri.
- Skor kedua tertinggi = shorts: masuk akal karena mirip celana.
- Persiapan input saat prediksi harus **sama persis** dengan latihan: ubah ukuran ke 299×299, array, tambahkan dimensi batch, lalu `preprocess_input`.

---

## 17. Lesson 13 — Ringkasan dan jalan lanjut

Yang sudah dikerjakan: pretrained Xception → ganti top → tuning (learning rate, dropout, augmentasi) → simpan checkpoint terbaik → model akhir ±90% akurasi test.

Jalan lanjut dari materi:

- Dataset lain (Zalando, dll.) atau proyek lain (kucing vs anjing, hotdog vs bukan).
- Library **albumentations** untuk augmentasi yang lebih beragam.
- Arsitektur lain di `keras.applications` (ResNet50, MobileNet).
- Framework lain: PyTorch (lesson 14).
- PR modul ini: terapkan pendekatan yang sama pada dataset **kucing vs anjing**.

---

## 18. Lesson 14 — Versi PyTorch (MobileNetV2, 224 px)

Folder `clone/pytorch` mengulang modul ini dengan PyTorch dan **MobileNetV2** (jauh lebih ringan daripada Xception). Teorinya tidak diulang. Perbandingan padanan:

| Keras | PyTorch |
|---|---|
| `model.fit()` | loop latih manual |
| `ImageDataGenerator` | `Dataset` + `DataLoader` + `transforms` |
| `keras.layers.Dense` | `nn.Linear` |
| `keras.Model` | kelas turunan `nn.Module` |
| `.keras` / `.h5` | `.pth` |
| `ModelCheckpoint` | `torch.save(...)` manual di dalam loop |
| `CategoricalCrossentropy(from_logits=True)` | `nn.CrossEntropyLoss` |
| otomatis | `.to(device)` eksplisit |

Tiga baris yang wajib dipahami di loop latih:

```python
model.train()          # dropout aktif
opt.zero_grad()        # bersihkan gradien batch sebelumnya (gradien menumpuk bila tidak dibersihkan)
loss.backward(); opt.step()
...
model.eval()           # dropout mati saat evaluasi/prediksi
```

Hasil di PC Anda (`s14_pytorch_mobilenet.py`, device = cpu, base beku, fitur di-cache, head 1280→100→10 dengan dropout 0,2, 20 epoch):

| Langkah | Waktu |
|---|---|
| Ekstraksi fitur train / val / test (224 px) | 105 / 12 / 9 dtk |
| Latih head 20 epoch | 3,5 dtk |

Learning rate:

| lr | train akhir | val akhir | val terbaik |
|--:|--:|--:|--:|
| **0,0001** | 0,905 | **0,859** | 0,868 |
| 0,001 | 0,987 | 0,842 | 0,859 |
| 0,01 | 0,934 | 0,818 | 0,818 |
| 0,1 | 0,259 | 0,238 | 0,238 |

- Pada **lr = 0,1 model runtuh**: val 0,238 = persis proporsi t-shirt (81/341). Ia hanya menebak kelas terbanyak.
- Di sini 0,0001 tampak sedikit lebih baik daripada 0,001, berbeda dari Keras/Xception. Selisih 0,017 itu kecil (±6 gambar), jadi jangan menganggap lr "terbaik" berlaku universal: pilihan bergantung pada model dan fitur.
- Checkpoint terbaik (lr = 0,001): **val 0,859, test 0,868.**

PyTorch/MobileNetV2 (224 px) dikalahkan Xception 299 px (test 0,903), sesuai harapan karena modelnya jauh lebih kecil. Tetapi total waktunya hanya ±2–3 menit.

Bagian ekspor **ONNX** di materi PyTorch tidak saya jalankan, jadi belum teruji di PC ini.

---

## 19. Cara membaca hasil dengan jujur

Validation 341 gambar → satu gambar = 0,29 poin persentase. Galat baku akurasi ≈ √(p(1−p)/n):

| akurasi | galat baku (n = 341) | galat baku (n = 372, test) |
|--:|--:|--:|
| 0,80 | ±2,2% | ±2,1% |
| 0,90 | ±1,6% | ±1,5% |

Artinya:

- **Selisih di bawah ±2% (≈ 7 gambar) tidak bisa dibedakan dari noise.** Itu mencakup hampir semua perbandingan di lesson 8 dan 9, dan pilihan lr di PyTorch.
- Semua eksperimen memakai **satu seed**. Mengulang dengan seed lain bisa membalik urutan.
- Perbedaan yang **jelas nyata**: 150→299 px (+9 poin), lr 0,0001 yang terlalu lambat, lr 0,1 yang runtuh (PyTorch), efek dropout dan augmentasi pada gap train–val.
- Validation dipakai untuk memilih parameter, jadi angka val sedikit terlalu optimis. **Test** dipakai untuk angka akhir. Test dievaluasi dua kali (lesson 11 dan 12) dengan model yang sama dan hasil sama, dan tidak ada keputusan modeling yang diambil dari angka itu.

Kalau Anda ingin kesimpulan lebih kuat: ulangi percobaan dengan 5 seed dan laporkan rata-rata ± simpangan baku. Karena head dilatih dari cache, itu hanya makan beberapa menit.

---

## 20. Masalah yang sempat terjadi (dan perbaikannya)

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| `AbortedError ... could not create a memory object` saat ekstraksi 299 px | Memori habis dengan batch 32 | `batch_size=8` untuk ekstraksi 299 px (hasil tidak berubah) |
| Kode materi gagal: `ImageDataGenerator` tidak ada | Dihapus di Keras 3 | `image_dataset_from_directory` + layer augmentasi |
| Peringatan "GPU support is not available on native Windows" | Normal: TF ≥ 2.11 tidak mendukung GPU di Windows asli | Abaikan, kita memang CPU-only |
| Prediksi Xception ngawur (`mixing_bowl 0,986`) | Lupa `preprocess_input` | Selalu pakai preprocessing yang sama dengan latihan |
| Peringatan `Skipping variable loading for optimizer` saat memuat model | Model dimuat dengan state optimizer yang tidak cocok | `load_model(..., compile=False)` lalu `compile(...)` ulang, dan `save(..., include_optimizer=False)`. Peringatan hilang dan akurasi tidak berubah |
| Instal TensorFlow ±10 menit | Paketnya besar (±2 GB total) | Sekali saja, sabar |

---

## 21. Waktu dan ruang di PC Anda

| Pekerjaan | Waktu |
|---|---|
| Instal TensorFlow + alat | ±9 menit 40 detik |
| Instal PyTorch CPU | ±2 menit 40 detik |
| Ekstraksi fitur Xception 150 px (train + val) | 3,5 menit (sekali) |
| Ekstraksi fitur Xception 299 px (train + val + test) | 11 menit (sekali) |
| Percobaan lr / checkpoint / inner / dropout (cache) | detik sampai ±1 menit per percobaan |
| Augmentasi, model utuh 150 px, 10 epoch | 16,5 menit |
| PyTorch, semua (ekstraksi + 4 lr + final) | ±2–3 menit (perkiraan dari log, tidak ditimer terpisah) |

Disk: `.venv` 2,3 GB, `cache` 38 MB, dataset 110 MB, model utuh ±85 MB.

---

## 22. Latihan mandiri

1. **Ulang dengan 5 seed.** Ulangi lesson 6 dan 9 dengan `seed_all(seed)` berbeda dan laporkan rata-rata ± simpangan baku. Apakah dropout 0,2 benar-benar lebih baik dari 0,0?
2. **Confusion matrix.** Hitung matriks kebingungan di test set dengan model akhir. Kelas mana yang paling sering tertukar? (Tebakan: longsleeve vs shirt, atau t-shirt vs shirt.) Bandingkan dengan proporsi kelas di test.
3. **Class weight.** Kelas tidak seimbang (t-shirt 795 vs skirt 112). Coba `class_weight` di `fit` dan lihat apakah recall skirt/hat naik.
4. **Fine-tuning.** Buka (unfreeze) beberapa lapisan terakhir Xception dengan learning rate sangat kecil (1e-5). Perkirakan waktunya dulu: ini tidak bisa memakai cache.
5. **Model lain.** Ganti Xception dengan `MobileNetV2` di Keras (224 px, ±1 menit per epoch) dan bandingkan akurasi dan kecepatannya.
6. **Proyek PR.** Terapkan pipeline yang sama pada kucing vs anjing.

---

## 23. Contekan cepat

```python
# data (Keras 3)
ds = keras.utils.image_dataset_from_directory("train", label_mode="categorical",
        class_names=CLASSES, image_size=(299, 299), batch_size=32)

# model transfer learning
base = keras.applications.Xception(weights="imagenet", include_top=False,
                                   pooling="avg", input_shape=(299, 299, 3))
base.trainable = False
x = base(inputs, training=False)
x = keras.layers.Dense(100, activation="relu")(x)
x = keras.layers.Dropout(0.2)(x)
outputs = keras.layers.Dense(10)(x)                      # logits

model.compile(optimizer=keras.optimizers.Adam(0.0005),
              loss=keras.losses.CategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])

# checkpoint
ckpt = keras.callbacks.ModelCheckpoint("m_{epoch:02d}_{val_accuracy:.3f}.keras",
                                       save_best_only=True, monitor="val_accuracy", mode="max")
```

| Istilah | Arti singkat |
|---|---|
| Transfer learning | Memakai model terlatih untuk tugas baru |
| Feature map | Hasil satu filter yang digeser di gambar |
| Global average pooling | Merata-ratakan tiap feature map menjadi 1 angka |
| Logits | Skor mentah sebelum softmax |
| Epoch | Satu putaran penuh melewati data latih |
| Learning rate | Besar langkah update bobot |
| Dropout | Mematikan neuron acak saat latihan |
| Augmentasi | Variasi acak dari gambar latih |
| Checkpoint | Menyimpan model saat ada perbaikan |
| Overfit | Train jauh lebih baik daripada validation |
