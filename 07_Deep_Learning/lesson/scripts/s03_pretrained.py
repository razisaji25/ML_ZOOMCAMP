"""Lesson 3: Xception hasil latihan ImageNet memprediksi foto kaos (t-shirt)."""
from common import *
from keras.applications.xception import Xception, preprocess_input, decode_predictions
from keras.utils import load_img

path = next((DATA / "train" / "t-shirt").glob("*.jpg"))
model = Xception(weights="imagenet", input_shape=(299, 299, 3))
print("jumlah parameter:", f"{model.count_params():,}")

x = np.array(load_img(path, target_size=(299, 299)))
X = np.array([x])                      # batch berisi 1 gambar
print("shape batch:", X.shape)

print("\n--- TANPA preprocess_input (salah) ---")
for _, name, p in decode_predictions(model.predict(X.astype("float32"), verbose=0), top=3)[0]:
    print(f"  {name:<22} {p:.3f}")

Xp = preprocess_input(X.astype("float32").copy())
print("rentang setelah preprocess:", Xp.min(), "sampai", Xp.max())
pred = model.predict(Xp, verbose=0)
print("shape prediksi:", pred.shape)
print("\n--- DENGAN preprocess_input (benar) ---")
for _, name, p in decode_predictions(pred, top=5)[0]:
    print(f"  {name:<22} {p:.3f}")
