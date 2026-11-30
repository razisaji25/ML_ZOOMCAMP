"""Lesson 11: model 'besar' 299x299 (lr 0.0005, inner 100, dropout 0.2).

Di CPU Anda satu epoch penuh Xception 299px = +- 6,5 menit (50 epoch = 5+ jam), jadi kita
cache fitur 299px SEKALI (+- 8-10 menit), lalu latih head 50 epoch dalam hitungan detik.
Konsekuensi: tanpa augmentasi (lihat lesson 11).
"""
from common import *

SIZE = 299
t0 = time.time()
Xtr, ytr = extract_features("train", SIZE, batch_size=8)
Xva, yva = extract_features("validation", SIZE, batch_size=8)
Xte, yte = extract_features("test", SIZE, batch_size=8)
print(f"ekstraksi fitur 299px: {(time.time() - t0) / 60:.1f} menit (hanya sekali; berikutnya dari cache)")

for f in OUT.glob("head_299_*.keras"):
    f.unlink()
checkpoint = keras.callbacks.ModelCheckpoint(
    str(OUT / "head_299_{epoch:02d}_{val_accuracy:.3f}.keras"),
    save_best_only=True, monitor="val_accuracy", mode="max")

seed_all()
model = make_head(learning_rate=0.0005, size_inner=100, droprate=0.2)
t0 = time.time()
h = model.fit(Xtr, onehot(ytr), epochs=50, batch_size=32,
              validation_data=(Xva, onehot(yva)), callbacks=[checkpoint], verbose=0).history
print(f"latih head 50 epoch: {time.time() - t0:.0f} dtk")

v = np.array(h["val_accuracy"])
print(f"train_akhir={h['accuracy'][-1]:.3f}  val_akhir={v[-1]:.3f}  val_terbaik={v.max():.3f} (epoch {v.argmax() + 1})")
best = sorted(OUT.glob("head_299_*.keras"))[-1]
print("checkpoint terbaik:", best.name)

best_model = keras.models.load_model(best)
loss, acc = best_model.evaluate(Xte, onehot(yte), verbose=0)
print(f"TEST accuracy (372 gambar) dengan checkpoint terbaik: {acc:.3f}  loss={loss:.3f}")

plt.figure(figsize=(7, 4))
plt.plot(h["accuracy"], label="train"); plt.plot(h["val_accuracy"], label="validation")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.grid(alpha=.3)
plt.title("Model 299px (fitur di-cache, tanpa augmentasi)")
plt.tight_layout(); plt.savefig(OUT / "11_large_299.png", dpi=110); plt.close()
