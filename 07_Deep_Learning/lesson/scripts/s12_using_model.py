"""Lesson 12: memakai model - rakit model utuh, evaluasi test, prediksi satu gambar."""
from common import *

SIZE = 299
best = sorted(OUT.glob("head_299_*.keras"))[-1]       # hasil s11
print("head terbaik:", best.name)
head = keras.models.load_model(best, compile=False)   # hanya bobot, tanpa state optimizer

base = xception_base(SIZE)
inputs = keras.Input(shape=(SIZE, SIZE, 3))
model = keras.Model(inputs, head(base(inputs, training=False)))
model.compile(loss=keras.losses.CategoricalCrossentropy(from_logits=True), metrics=["accuracy"])

# simpan model utuh -> satu file siap pakai (di Keras 3 format .keras menggantikan .h5)
out_file = OUT / "clothing_xception_299.keras"
model.save(out_file, include_optimizer=False)   # hanya arsitektur + bobot untuk inferensi
print(f"model utuh disimpan: {out_file.name} ({out_file.stat().st_size / 1e6:.0f} MB)")

# muat ulang seperti di notebook baru
model = keras.models.load_model(out_file, compile=False)
model.compile(loss=keras.losses.CategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
test_ds = make_ds("test", SIZE, xception_preprocess, shuffle=False)
t0 = time.time()
loss, acc = model.evaluate(test_ds, verbose=0)
print(f"TEST (372 gambar, model utuh): accuracy={acc:.4f} loss={loss:.4f}  [{time.time() - t0:.0f} dtk]")

# prediksi satu gambar celana
path = next((DATA / "test" / "pants").glob("*.jpg"))
img = keras.utils.load_img(path, target_size=(SIZE, SIZE))
X = xception_preprocess(np.array([np.array(img)]).astype("float32"))
logits = model.predict(X, verbose=0)[0]
probs = np.exp(logits - logits.max()); probs /= probs.sum()          # softmax manual
print("\nfile:", path.name)
print(f"{'kelas':<12}{'logit':>9}{'probabilitas':>14}")
for i in np.argsort(-logits):
    print(f"{CLASSES[i]:<12}{logits[i]:>9.2f}{probs[i]:>14.3f}")
