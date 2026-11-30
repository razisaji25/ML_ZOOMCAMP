"""Lesson 10: data augmentation. Augmentasi harus dihitung ulang tiap epoch, jadi
cache fitur TIDAK bisa dipakai; kita latih model utuh (Xception 150px) di CPU.

Pemakaian:  python s10_augmentation.py [jumlah_epoch]   (default 10, +- 2 menit/epoch)
"""
import sys
from common import *

SIZE = 150
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
LR, INNER, DROP = 0.001, 100, 0.2

augment = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(10 / 360),        # +- 10 derajat
    keras.layers.RandomZoom(0.1),                 # zoom +- 10%
    keras.layers.RandomTranslation(0.05, 0.05),   # geser +- 5%
])

# 1) Pembanding: TANPA augmentasi, jalur cache (detik)
Xtr, ytr = extract_features("train", SIZE)
Xva, yva = extract_features("validation", SIZE)
seed_all()
base_model = make_head(LR, INNER, DROP)
hb = base_model.fit(Xtr, onehot(ytr), epochs=EPOCHS, batch_size=32,
                    validation_data=(Xva, onehot(yva)), verbose=0).history

# 2) DENGAN augmentasi (hanya pada train! validation tetap apa adanya)
train_ds = make_ds("train", SIZE, xception_preprocess, shuffle=True, augment=augment)
val_ds = make_ds("validation", SIZE, xception_preprocess, shuffle=False)
seed_all()
model, _ = make_full_model(SIZE, LR, INNER, DROP)
t0 = time.time()
ha = model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds, verbose=2).history
print(f"waktu latih dengan augmentasi: {(time.time() - t0) / 60:.1f} menit")

print(f"\n{'':<22}{'train_akhir':>12}{'val_akhir':>11}{'val_terbaik':>13}{'gap':>7}")
for name, h in [("tanpa augmentasi", hb), ("dengan augmentasi", ha)]:
    print(f"{name:<22}{h['accuracy'][-1]:>12.3f}{h['val_accuracy'][-1]:>11.3f}"
          f"{max(h['val_accuracy']):>13.3f}{gap(h):>7.3f}")

plt.figure(figsize=(7, 4))
plt.plot(hb["val_accuracy"], label="val - tanpa augmentasi")
plt.plot(ha["val_accuracy"], label="val - dengan augmentasi")
plt.plot(hb["accuracy"], "--", label="train - tanpa")
plt.plot(ha["accuracy"], "--", label="train - dengan")
plt.xlabel("epoch"); plt.legend(); plt.grid(alpha=.3)
plt.title("Efek augmentasi (Xception 150px)")
plt.tight_layout(); plt.savefig(OUT / "10_augmentation.png", dpi=110); plt.close()

# contoh gambar hasil augmentasi
import keras as _k
img = _k.utils.load_img(next((DATA / "train" / "t-shirt").glob("*.jpg")), target_size=(SIZE, SIZE))
arr = np.array([np.array(img)]).astype("float32")
fig, axs = plt.subplots(1, 6, figsize=(12, 2.3))
axs[0].imshow(arr[0].astype("uint8")); axs[0].set_title("asli")
for i in range(1, 6):
    axs[i].imshow(augment(arr, training=True)[0].numpy().astype("uint8")); axs[i].set_title(f"aug {i}")
for a in axs: a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "10_contoh_augmentasi.png", dpi=110); plt.close()
