"""Lesson 7: ModelCheckpoint - simpan model hanya saat val_accuracy membaik."""
from common import *

SIZE = 150
Xtr, ytr = extract_features("train", SIZE)
Xva, yva = extract_features("validation", SIZE)

for f in OUT.glob("head_v1_*.keras"):
    f.unlink()

checkpoint = keras.callbacks.ModelCheckpoint(
    str(OUT / "head_v1_{epoch:02d}_{val_accuracy:.3f}.keras"),
    save_best_only=True,
    monitor="val_accuracy",
    mode="max",
    verbose=0,
)

seed_all()
model = make_head(learning_rate=0.001)
h = model.fit(Xtr, onehot(ytr), epochs=10, batch_size=32,
              validation_data=(Xva, onehot(yva)), callbacks=[checkpoint], verbose=0)

print("val_accuracy per epoch:", [round(v, 3) for v in h.history["val_accuracy"]])
files = sorted(OUT.glob("head_v1_*.keras"))
print("\nfile checkpoint yang tersimpan (satu per perbaikan):")
for f in files:
    print(f"  {f.name}  ({f.stat().st_size / 1024:.0f} KB)")

best = files[-1]
loaded = keras.models.load_model(best)
loss, acc = loaded.evaluate(Xva, onehot(yva), verbose=0)
print(f"\nmuat kembali {best.name}: val_accuracy = {acc:.3f}")
