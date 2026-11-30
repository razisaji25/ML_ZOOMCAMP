"""Lesson 5: transfer learning (Xception beku + head sendiri), versi hemat CPU.

Karena base model dibekukan, vektor 2048-d tiap gambar tidak pernah berubah.
Jadi vektor dihitung SEKALI (extract_features) lalu head dilatih berkali-kali dalam detik.
"""
from common import *

SIZE = 150
seed_all()

t0 = time.time()
Xtr, ytr = extract_features("train", SIZE)
Xva, yva = extract_features("validation", SIZE)
print(f"semua fitur siap dalam {time.time() - t0:.0f} dtk; shape train: {Xtr.shape}")

# --- latih head: persis seperti materi (Dense(10), Adam lr=0.01, 10 epoch)
model = make_head(learning_rate=0.01)
model.summary()
t0 = time.time()
h = model.fit(Xtr, onehot(ytr), epochs=10, batch_size=32,
              validation_data=(Xva, onehot(yva)), verbose=2)
print(f"waktu latih 10 epoch: {time.time() - t0:.1f} dtk")
print(f"val_accuracy akhir: {h.history['val_accuracy'][-1]:.3f} | "
      f"terbaik: {max(h.history['val_accuracy']):.3f} | "
      f"train_accuracy akhir: {h.history['accuracy'][-1]:.3f}")
plt.figure(figsize=(7, 4))
plt.plot(h.history["accuracy"], label="train")
plt.plot(h.history["val_accuracy"], label="validation")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.grid(alpha=.3)
plt.title("Transfer learning v1 (Xception 150px, lr=0.01)")
plt.tight_layout(); plt.savefig(OUT / "05_transfer_v1.png", dpi=110); plt.close()

# --- bukti: model 'utuh' (gambar -> base -> head) memberi logit yang sama dengan jalur cache
print("\nBukti kesetaraan jalur cache vs model utuh:")
base = xception_base(SIZE)
inputs = keras.Input(shape=(SIZE, SIZE, 3))
vectors = base(inputs, training=False)            # training=False penting (lihat materi)
outputs = model(vectors)
full = keras.Model(inputs, outputs)
xb, yb = next(iter(make_ds("validation", SIZE, xception_preprocess, shuffle=False)))
logit_full = full.predict(xb, verbose=0)
logit_cache = model.predict(Xva[:32], verbose=0)
print("  selisih maksimum logit:", float(np.abs(logit_full - logit_cache).max()))
