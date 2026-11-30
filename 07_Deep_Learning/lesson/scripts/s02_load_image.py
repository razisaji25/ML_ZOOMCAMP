"""Lesson 2: memuat gambar dan melihatnya sebagai array NumPy."""
from common import DATA
import numpy as np
from keras.utils import load_img

path = next((DATA / "train" / "t-shirt").glob("*.jpg"))
print("file:", path.name)

img_asli = load_img(path)
print("ukuran asli (lebar, tinggi):", img_asli.size)

img = load_img(path, target_size=(150, 150))
x = np.array(img)
print("shape:", x.shape, "| dtype:", x.dtype, "| min/max:", x.min(), x.max())
print("satu piksel (R, G, B):", x[75, 75])
print("ukuran memori:", x.nbytes, "byte = 150 x 150 x 3")
