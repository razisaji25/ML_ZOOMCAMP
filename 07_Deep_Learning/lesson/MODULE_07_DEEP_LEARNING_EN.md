# Module 7 — Neural Networks and Deep Learning (no-GPU PC edition)

A study guide you can **run directly on your PC**, based on the ML Zoomcamp `08-deep-learning` module (commit `da53bea`, copied to `../clone`). The original material was written for a GPU and Keras 2. Here every piece of code has been adapted to TensorFlow 2.21 / Keras 3 and **tested on your machine**. Every number below is a real result from your PC, not copied from the videos.

**PC specs used for testing:**

| Component | Spec |
|---|---|
| OS | Windows 11 Home Single Language |
| CPU | Intel Core i7-11390H, 4 cores / 8 threads |
| RAM | 15.7 GB (~4.9 GB free during the 299 px run) |
| GPU | Intel Iris Xe, no NVIDIA/CUDA, so everything trains on the **CPU** |
| Disk | C: ~39 GB free |
| Software | Python venv, TensorFlow 2.21.0, Keras 3.15.1 (optional CPU PyTorch for lesson 14) |

The effect of each component is covered in section 2.

Indonesian version: [MODUL_07_DEEP_LEARNING_ID.md](MODUL_07_DEEP_LEARNING_ID.md)

---

## 1. One-page summary

| Item | Result |
|---|---|
| Problem | Classify photos into 10 clothing types (dress, hat, longsleeve, outwear, pants, shirt, shoes, shorts, skirt, t-shirt) |
| Data | 3,068 train / 341 validation / 372 test, 3,781 images in total |
| Method | *Transfer learning*: Xception pre-trained on ImageNet is frozen, and only the dense layers on top are trained |
| Best result on this PC | **val 0.909, test 0.903** (299×299 model) |
| Original course reference | val 0.903, test 0.898 (on a GPU, with augmentation) |
| The CPU trick | Compute each image's vector **once**, cache it, then train the head many times in seconds |
| PyTorch (MobileNetV2, 224 px) | **test 0.868**, everything done in about 2–3 minutes |

The three most useful lessons:

1. Use a **pre-trained model** and train only its top. That is why 3,068 images are enough for ~90% accuracy.
2. On a CPU, **feature caching** is the difference between "1 hour per experiment" and "7 seconds per experiment".
3. A 341-image validation set is small. **Differences below ~2% are noise**, not evidence.

---

## 2. Your PC and what it means

| Component | Spec | Consequence |
|---|---|---|
| CPU | Intel i7-11390H, 4 cores / 8 threads | All training runs on the CPU |
| RAM | 15.7 GB | Enough, but 299 px with batch 32 once failed (see section 20) |
| GPU | Intel Iris Xe (no NVIDIA) | **No CUDA.** TensorFlow on native Windows has not supported GPUs since 2.11, so the "GPU support is not available on native Windows" message in the log is normal |
| Disk | ~39 GB free on C: | venv ~2.3 GB, cache 38 MB, dataset 110 MB |

So **we do not follow the course literally.** Measured speeds on your PC:

| Model and size | Forward pass, 32 images | Estimated 1 epoch (3,068 images) |
|---|---|---|
| Xception 150×150 | 0.99 s | ~1.6 min |
| MobileNetV2 224×224 | 0.61 s | ~1.0 min |
| Xception 299×299 | 4.03 s | ~6.4 min, so **50 epochs = 5+ hours** |

The original course trains 4 learning rates × 10 epochs, then 3 layer sizes, 4 dropout rates × 30 epochs, and a 299 px model × 50 epochs. On this CPU that would take days. Lesson 5 explains the fix.

---

## 3. Setup (one time)

All commands run from `07_Deep_Learning/lesson`.

```powershell
# 1. Python 3.11 environment with uv
uv venv --python 3.11 .venv

# 2. TensorFlow + helpers (~10 min, ~2 GB)
uv pip install -p .venv tensorflow matplotlib pillow numpy

# 3. (optional) PyTorch CPU build, for lesson 14 (~3 min)
uv pip install -p .venv torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. dataset (110 MB)
git clone --depth 1 https://github.com/alexeygrigorev/clothing-dataset-small.git data/clothing-dataset-small
```

Installed and tested versions: Python 3.11, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6, Pillow 13.0.0, torch 2.15.0+cpu, torchvision 0.29.2+cpu.

Run scripts (not notebooks, so they can run in the background):

```powershell
.venv\Scripts\python.exe scripts\s01_cek_dataset.py
```

Folder layout:

```text
lesson/
  scripts/   common.py + s01 ... s14 (one script per lesson)
  data/      clothing-dataset-small (not tracked in git)
  cache/     extracted Xception features (.npz)
  outputs/   plots (.png), logs, trained models
```

---

## 4. What differs from the original material

### 4a. Because of Keras 3 (the original code would fail)

| Original (Keras 2) | On this PC (Keras 3) |
|---|---|
| `ImageDataGenerator(...).flow_from_directory(...)` | **Removed.** Use `keras.utils.image_dataset_from_directory(...)` |
| `ImageDataGenerator(rotation_range=..., zoom_range=...)` | `RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation` layers |
| `from tensorflow.keras.preprocessing.image import load_img` | `from keras.utils import load_img` |
| `model.save_weights('x.h5', save_format='h5')` | `model.save('x.keras')` (the `.keras` format) |
| `ModelCheckpoint('x_{epoch:02d}_{val_accuracy:.3f}.h5')` | File name ends in `.keras`, same template |
| `keras.models.load_model('x.h5')` | `keras.models.load_model('x.keras')` |

### 4b. Because of the CPU

| Original (GPU) | On this PC | Why |
|---|---|---|
| Train the full model for every experiment | Compute the 2048-number vector **once**, train the head from the cache | The base is frozen, so each image's vector never changes |
| 299 px model with augmentation, 50 epochs | 299 px from cache, **no augmentation** | Augmentation must be recomputed every epoch, so a cache cannot be used |
| Batch 32 at 299 px | Batch **8** during 299 px extraction | Batch 32 ran out of memory |
| Validation augmented (a bug in the video) | Validation **not** augmented | Matches the correction in the course text |

The cache does not change the results. The proof is in lesson 5.

---

## 5. Lesson 1 — Fashion classification

**The idea.** A classifieds website: a seller uploads a photo of a t-shirt, a backend service predicts the category "t-shirt", and the seller just clicks *publish*. That is faster than picking a category by hand.

**From tables to images.** Earlier modules used tables (CSV). Now the input is an image, and the fitting model is a *convolutional neural network* (CNN).

**Data** (`s01_cek_dataset.py`):

| Class | Train | Validation | Test |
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
| **Total** | **3,068** | **341** | **372** |

**Two things to notice in this table:**

- **The classes are imbalanced.** In validation, t-shirt is 81 of 341 images (23.8%). A model that always answers "t-shirt" already scores ~24%. So 24% is the floor, not 10%.
- **Test does not look like validation.** Shoes: 26 images in validation but 73 in test. The test score can differ from validation because of composition, not only overfitting.

---

## 6. Lesson 2 — TensorFlow and Keras: images as numbers

Keras is a layer on top of TensorFlow that makes models easier to build, train, and use. Since TensorFlow 2.0 Keras is part of TensorFlow.

```python
from keras.utils import load_img
import numpy as np

img = load_img(path, target_size=(150, 150))     # PIL image, resized
x = np.array(img)
print(x.shape, x.dtype)                          # (150, 150, 3) uint8
```

Result (`s02_load_image.py`):

```text
original size (width, height): (400, 534)
shape: (150, 150, 3) | dtype: uint8 | min/max: 0 255
one pixel (R, G, B): [145 145 137]
memory size: 67500 bytes = 150 x 150 x 3
```

- An image is a 3-D array: **height × width × 3 channels (R, G, B)**.
- Each number is 0–255 (`uint8`: *unsigned* 8 bits = 1 byte).
- The network needs a fixed size. Common sizes: 299, 224, 150. Smaller images train faster. 299 px has ~4× the pixels of 150, so it is ~4× slower.

---

## 7. Lesson 3 — Pre-trained models (Xception + ImageNet)

**ImageNet**: 1,000 object classes and about 1.3 million training images. Large companies and universities trained architectures (Xception, VGG, ResNet, MobileNet...) on it and shared the weights. Xception is chosen because it is small, accurate, and reasonably fast.

```python
from keras.applications.xception import Xception, preprocess_input, decode_predictions
model = Xception(weights="imagenet", input_shape=(299, 299, 3))   # ~92 MB download, once
X = np.array([x])                       # shape (1, 299, 299, 3): a batch of 1 image
X = preprocess_input(X.astype("float32"))
pred = model.predict(X)                 # shape (1, 1000)
decode_predictions(pred, top=5)
```

Result (`s03_pretrained.py`), on one t-shirt photo from the dataset:

| | Top prediction |
|---|---|
| **Without** `preprocess_input` | `mixing_bowl 0.986` (nonsense) |
| **With** `preprocess_input` | `jersey 0.888`, then maillot, torch, apron, sleeping_bag |

Lessons:

- The model must receive input **with exactly the same preprocessing** it was trained with. For Xception, pixels 0–255 are mapped to −1…+1. Forgetting this gives nonsense predictions with no error message.
- `jersey` is close, but ImageNet **has no t-shirt class**. That is why we cannot use it as-is and retrain its top (lesson 5).
- Full model parameters: 22,910,480.

---

## 8. Lesson 4 — How a CNN works (the theory used in practice)

The model has two kinds of layers:

**Convolutional layers** hold small *filters* (e.g. 5×5) slid across the image. At each position the filter's similarity to that image patch is computed. The result is one **feature map** per filter.

- Layer 1 learns simple patterns (lines, edges), layer 2 combines them (corners, circles), layer 3 forms parts (sleeves). These filters are **learned automatically**, not designed by us.
- The final convolutional output is summarized into a **vector** (for Xception: 2,048 numbers). This vector is the image's "representation".

**Dense layers** turn that vector into predictions.

- For 2 classes: logistic regression with *sigmoid*. For many classes: several logistic regressions at once with *softmax*.
- A dense layer is a **matrix multiplication** `W · x`. It is "dense" because every input connects to every output.

**Pooling** shrinks feature maps to reduce parameters. Our model uses *global average pooling*: each feature map (e.g. 5×5) is averaged into **one number**. From 5×5×2,048 down to 2,048.

The full flow for our case:

```text
image → [Xception convolutional layers] → vector 2048 → [dense] → 10 scores
```

For deeper theory the course points to CS231n and CNN Explainer.

---

## 9. Lesson 5 — Transfer learning (the heart of this module)

**The idea.** Xception's convolutional layers are already good at turning any image into a vector (training them takes millions of images). Its built-in dense layers are specific to the 1,000 ImageNet classes. So:

1. **Keep** the convolutional layers (frozen).
2. **Drop** the built-in dense layers and train our own for 10 clothing classes.

### The model in Keras

```python
base_model = keras.applications.Xception(weights="imagenet", include_top=False,
                                         input_shape=(150, 150, 3))
base_model.trainable = False                       # freeze

inputs  = keras.Input(shape=(150, 150, 3))
base    = base_model(inputs, training=False)       # training=False matters!
vectors = keras.layers.GlobalAveragePooling2D()(base)
outputs = keras.layers.Dense(10)(vectors)          # 10 scores (logits)
model   = keras.Model(inputs, outputs)
```

- `include_top=False` = without the built-in dense layers.
- `training=False` stops certain layers inside the base from changing behaviour during training. Without it, accuracy was poor in the course.
- `Dense(10)` without `softmax` means the output is **logits** (raw scores), not probabilities.

### Optimizer and loss

```python
optimizer = keras.optimizers.Adam(learning_rate=0.01)
loss      = keras.losses.CategoricalCrossentropy(from_logits=True)
model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
```

- **Adam**: the recommended default optimizer. Its most important parameter is the *learning rate*.
- **CategoricalCrossentropy**: loss for multi-class classification (binary: binary cross-entropy; regression: MSE).
- `from_logits=True` means "the output has not gone through softmax; compute softmax inside the loss" (more numerically stable).
- **Epoch** = one full pass over the data. 3,068 images / 32 per batch = 96 steps per epoch.

### The CPU trick: cache the features

Because the base is frozen, each image's 2,048-number vector **never changes** during training. So we compute it once, save it, and train the head from those numbers.

```python
Xtr, ytr = extract_features("train", 150)          # once: 182 s
Xva, yva = extract_features("validation", 150)     # once: 22 s
model = make_head(learning_rate=0.01)              # just Dense(10) on top of the vector
model.fit(Xtr, onehot(ytr), epochs=10, batch_size=32, validation_data=(Xva, onehot(yva)))
```

| | Train the full model | With cached features |
|---|---|---|
| 10 epochs on this PC | ~16 min | **7.1 s** |
| Feature extraction (once) | — | 210 s |

**Proof that the results are equivalent:** I assembled the full model (image → Xception → head) and compared its logits with the cached path on the same 32 images. Maximum difference: **0.0000191** (floating-point rounding). Both do the same computation.

Result of `s05_transfer_learning.py` (lr = 0.01, 10 epochs, no tuning):

| | Value |
|---|---|
| final train accuracy | 0.960 |
| final val accuracy | 0.771 |
| best val accuracy | 0.783 |

The original course reports ~0.80. Ours is 0.77–0.78: the gap is within noise (see section 19). Train near 0.96 versus val ~0.77 is an early sign of **overfitting**.

---

## 10. Lesson 6 — Tuning the learning rate

**The book analogy.** Learning rate = how fast you read:
- Too fast (1 book/day): lots read but shallow, and you do badly on the exam (validation).
- Too slow (1 book/year): you understand it, but you barely progress.
- Medium: enough learning *and* you can apply it.

Experiment (`s06_learning_rate.py`, 10 epochs each, Dense(10) head):

| learning rate | final train | final val | best val | best epoch | gap (train − val) |
|--:|--:|--:|--:|--:|--:|
| 0.0001 | 0.781 | 0.795 | 0.795 | 10 | −0.013 |
| **0.001** | 0.953 | **0.818** | 0.827 | 6 | 0.135 |
| 0.01 | 0.934 | 0.730 | 0.786 | 7 | 0.203 |
| 0.1 | 0.911 | 0.754 | 0.783 | 7 | 0.157 |

How to read it:

- **0.0001**: too slow. Train is only 0.78 after 10 epochs (*underfit*).
- **0.01 and 0.1**: high train, val collapses, wide gap = more *overfit* and a jumpy val curve.
- **0.001**: highest final val and the most stable. This is also the value the original course picks.

Plots: `outputs/06_lr_val.png`, `outputs/06_lr_train.png`.

> Honest note: this is one *seed* and validation has only 341 images. The winner is clear only for the extreme cases (0.0001 is too slow). The gap between 0.001 and 0.01 in best val (0.827 vs 0.786) is about 14 images, or ~2 standard errors: suggestive but not certain.

---

## 11. Lesson 7 — Checkpointing

Val accuracy goes up and down between epochs, and the model from the last epoch is not necessarily the best. A **checkpoint** saves the model only when val accuracy improves.

```python
checkpoint = keras.callbacks.ModelCheckpoint(
    "outputs/head_v1_{epoch:02d}_{val_accuracy:.3f}.keras",
    save_best_only=True,
    monitor="val_accuracy",
    mode="max",                  # accuracy: higher is better. For a loss use "min"
)
model.fit(..., callbacks=[checkpoint])
```

- The file name carries the epoch number and the value: `head_v1_06_0.827.keras`.
- `save_best_only=True` → a new file only when there is an improvement.

Result (`s07_checkpoint.py`, lr = 0.001):

```text
val_accuracy per epoch: [0.762, 0.795, 0.815, 0.815, 0.818, 0.827, 0.824, 0.821, 0.818, 0.818]
saved files: head_v1_01_0.762, 02_0.795, 03_0.815, 05_0.818, 06_0.827
reloaded head_v1_06_0.827.keras: val_accuracy = 0.827
```

Epoch 4 (0.815) produced no file because it was not better than epoch 3 (0.815). Epochs 7–10 did not either. The best model is from epoch 6, not epoch 10.

A callback is code Keras calls at the end of each epoch. The training history and *early stopping* work the same way.

---

## 12. Lesson 8 — Adding more layers (inner dense layer)

An extra dense layer with a **ReLU activation** (`f(x) = max(0, x)`) can sit between the vector and the output. Without a non-linear activation, stacking dense layers is the same as one layer.

```python
inner   = keras.layers.Dense(size_inner, activation="relu")(vectors)
outputs = keras.layers.Dense(10)(inner)
```

Result (`s08_inner_layer.py`, lr = 0.001, 10 epochs):

| inner layer | head parameters | best val | final val | gap |
|---|--:|--:|--:|--:|
| none | 20,490 | 0.827 | 0.818 | 0.135 |
| 10 | 20,600 | 0.783 | 0.783 | 0.133 |
| 100 | 205,910 | 0.804 | 0.783 | 0.202 |
| 1000 | 2,059,010 | 0.795 | 0.783 | 0.207 |

Same conclusion as the original course: **a bigger layer is not clearly better.** In this run the version without an inner layer is even the highest. Rule of thumb: if a more complex model does not win, pick the simpler one. The course keeps `size_inner=100` for the next experiments so it can try regularization.

---

## 13. Lesson 9 — Regularization and dropout

A model can memorize details (say, a logo on a shirt) instead of the general shape. **Dropout** randomly switches off some neurons at each training step, so the model cannot rely on one detail.

```python
inner = keras.layers.Dense(100, activation="relu")(vectors)
drop  = keras.layers.Dropout(droprate)(inner)
outputs = keras.layers.Dense(10)(drop)
```

- `droprate=0.5` → 50% of neurons are switched off each step (only during training, not during prediction).
- Dropout slows learning, so train longer: **30 epochs**.

Result (`s09_dropout.py`, inner = 100, lr = 0.001, 30 epochs):

| droprate | final train | final val | best val (epoch) | mean val, last 10 epochs | gap |
|--:|--:|--:|--:|--:|--:|
| 0.0 | 0.999 | 0.812 | 0.812 (24) | 0.810 | 0.187 |
| 0.2 | 0.997 | 0.821 | 0.830 (6) | 0.804 | 0.176 |
| 0.5 | 0.964 | 0.812 | 0.833 (7) | 0.809 | 0.152 |
| 0.8 | 0.739 | 0.818 | 0.827 (28) | 0.811 | −0.079 |

What can be said with confidence:

- Dropout **lowers train accuracy** (0.999 → 0.739 at 0.8). That is the expected regularization effect.
- Without dropout, train reaches ~100% (memorization).

What **cannot** be said:

- **Val accuracy is about the same at every droprate (0.81–0.83).** The differences are far below the noise. The original course picks 0.2 and nothing here contradicts it, but this data does not prove that 0.2 beats 0.0 or 0.5 either.
- The val peak at epochs 6–7 is easy to read as a "trend". It is random fluctuation.

Why 0.2 is still a reasonable choice: small, harmless, and cheap protection against overfitting. Do not set 0.8: too aggressive.

---

## 14. Lesson 10 — Data augmentation

Augmentation creates new variations of existing images (flip, rotate, shift, zoom) so the model never sees exactly the same image twice.

```python
augment = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(10 / 360),        # ±10°
    keras.layers.RandomZoom(0.1),                 # ±10%
    keras.layers.RandomTranslation(0.05, 0.05),   # ±5%
])
train_ds = make_ds("train", 150, xception_preprocess, shuffle=True, augment=augment)
val_ds   = make_ds("validation", 150, xception_preprocess, shuffle=False)   # NO augmentation
```

Golden rule: **augment only the training data.** Validation must stay identical so scores are comparable between epochs. (The original video accidentally augmented validation, and the course text admits it was a bug.)

Because augmentation must be recomputed every epoch, **the cache cannot be used** here. The full model trains on the CPU: ~100 s per epoch, **16.5 minutes** for 10 epochs (`s10_augmentation.py`, inner = 100, dropout = 0.2, lr = 0.001).

| | final train | final val | best val | gap |
|---|--:|--:|--:|--:|
| no augmentation | 0.972 | 0.804 | 0.830 | 0.168 |
| with augmentation | 0.876 | 0.809 | 0.818 | 0.067 |

Read it carefully:

- Augmentation **shrinks the overfitting gap** from 0.168 to 0.067 (the model stops memorizing).
- But **val accuracy does not improve** (0.804 vs 0.809, the same). The same happened in the original course ("augmentation did not really help in this experiment").
- Augmentation usually needs longer training (the course uses 50 epochs). Here it is only 10, so the conclusion is not final.

Example augmented images: `outputs/10_contoh_augmentasi.png`.

**How to choose augmentations:** use judgement. If you never expect upside-down images in real life, do not use a vertical flip. Treat augmentations as hyperparameters: try 10–20 epochs and compare. "Tuning neural networks is more art than science."

---

## 15. Lesson 11 — The larger 299×299 model

During experiments we used 150 px because it is ~4× faster. Now that the parameters are chosen (small learning rate, inner = 100, dropout = 0.2), it is time for full-size 299×299 input with a **learning rate of 0.0005** (in the course 0.001 made val too jumpy).

On your CPU one full epoch of Xception at 299 px takes ~6.5 min, so 50 epochs is over 5 hours. The solution (`s11_large_model_299.py`): cache the 299 px features once, then train the head.

| Step | Time |
|---|---|
| Extract train features at 299 px (3,068 images) | 529 s |
| validation (341) | 61 s |
| test (372) | 65 s |
| **Total extraction (once)** | **11.0 min** |
| Train head, 50 epochs | **26 s** |

Result:

| | Value |
|---|---|
| final train | 0.998 |
| final val | 0.906 |
| **best val** | **0.909** (epoch 23) |
| **test accuracy** (372 images, best checkpoint) | **0.903** (loss 0.336) |

Checkpoint trail: `head_299_01_0.836 → 02_0.859 → 03_0.883 → 08_0.891 → 10_0.897 → 14_0.900 → 17_0.903 → 23_0.909`.

Compared with the original course: val 0.903 / test 0.898. Yours is slightly higher, but on a 372-image test set a 0.005 difference is less than 2 images. Essentially **equal**, reached without a GPU and without augmentation.

Worth knowing: without augmentation, train reaches 0.998 while val is 0.91. There is room to improve via augmentation, but it costs hours on a CPU. That is a deliberate trade-off.

Key lesson: **the larger input (299 vs 150 px) raises val from ~0.82 to ~0.91.** That 9-point gap is far above the noise, unlike almost every hyperparameter tweak before it.

---

## 16. Lesson 12 — Using the model

`s12_using_model.py` assembles a full model from the best head and Xception, saves it as one file, reloads it, and tests it.

```python
head  = keras.models.load_model("head_299_23_0.909.keras", compile=False)
base  = xception_base(299)
model = keras.Model(inputs, head(base(inputs, training=False)))
model.save("clothing_xception_299.keras", include_optimizer=False)      # ~85 MB

# reload as in a fresh notebook
model = keras.models.load_model("clothing_xception_299.keras", compile=False)
model.compile(loss=keras.losses.CategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.evaluate(test_ds)
```

Result:

| | Value |
|---|---|
| Test accuracy (full model, 372 images) | **0.9032**, loss 0.3362, 38–51 s |
| Test accuracy from the cache (lesson 11) | 0.903, loss 0.336 |

The two paths give the same number, so the reloaded full model works correctly. Val 0.909 versus test 0.903 being close means **no sign of overfitting to the validation set**.

Prediction for one photo of pants:

| class | logit | probability |
|---|--:|--:|
| **pants** | **12.60** | **1.000** |
| shorts | 3.46 | 0.000 |
| dress | 0.30 | 0.000 |
| others | negative | 0.000 |

- The model output is **logits** (raw scores), not probabilities. For probabilities, apply softmax yourself.
- The runner-up is shorts: sensible, since shorts look like pants.
- Input preparation at prediction time must be **exactly** the same as in training: resize to 299×299, make an array, add the batch dimension, then `preprocess_input`.

---

## 17. Lesson 13 — Summary and next steps

What was done: pre-trained Xception → replace the top → tune (learning rate, dropout, augmentation) → save the best checkpoint → final model with ~90% test accuracy.

Next steps from the course:

- Other datasets (Zalando, etc.) or other projects (cats vs dogs, hotdog vs not hotdog).
- The **albumentations** library for richer augmentations.
- Other architectures in `keras.applications` (ResNet50, MobileNet).
- Another framework: PyTorch (lesson 14).
- The module homework: apply the same approach to a **cats vs dogs** dataset.

---

## 18. Lesson 14 — The PyTorch version (MobileNetV2, 224 px)

The `clone/pytorch` folder redoes this module in PyTorch with **MobileNetV2** (much lighter than Xception). The theory is not repeated. Equivalents:

| Keras | PyTorch |
|---|---|
| `model.fit()` | manual training loop |
| `ImageDataGenerator` | `Dataset` + `DataLoader` + `transforms` |
| `keras.layers.Dense` | `nn.Linear` |
| `keras.Model` | a subclass of `nn.Module` |
| `.keras` / `.h5` | `.pth` |
| `ModelCheckpoint` | manual `torch.save(...)` inside the loop |
| `CategoricalCrossentropy(from_logits=True)` | `nn.CrossEntropyLoss` |
| automatic | explicit `.to(device)` |

Three lines you must understand in the training loop:

```python
model.train()          # dropout on
opt.zero_grad()        # clear the previous batch's gradients (gradients accumulate otherwise)
loss.backward(); opt.step()
...
model.eval()           # dropout off for evaluation/prediction
```

Result on your PC (`s14_pytorch_mobilenet.py`, device = cpu, frozen base, cached features, head 1280→100→10 with dropout 0.2, 20 epochs):

| Step | Time |
|---|---|
| Feature extraction train / val / test (224 px) | 105 / 12 / 9 s |
| Train the head, 20 epochs | 3.5 s |

Learning rate:

| lr | final train | final val | best val |
|--:|--:|--:|--:|
| **0.0001** | 0.905 | **0.859** | 0.868 |
| 0.001 | 0.987 | 0.842 | 0.859 |
| 0.01 | 0.934 | 0.818 | 0.818 |
| 0.1 | 0.259 | 0.238 | 0.238 |

- At **lr = 0.1 the model collapses**: val 0.238 is exactly the share of t-shirts (81/341). It just guesses the most common class.
- Here 0.0001 looks slightly better than 0.001, unlike Keras/Xception. The 0.017 gap is small (~6 images), so do not assume a "best" lr carries over: the choice depends on the model and features.
- Best checkpoint (lr = 0.001): **val 0.859, test 0.868.**

PyTorch/MobileNetV2 (224 px) is beaten by Xception at 299 px (test 0.903), as expected since the model is far smaller. But the total time is only ~2–3 minutes.

I did not run the **ONNX export** part of the PyTorch material, so it is untested on this PC.

---

## 19. Reading results honestly

Validation has 341 images, so one image = 0.29 percentage points. The standard error of accuracy ≈ √(p(1−p)/n):

| accuracy | std. error (n = 341) | std. error (n = 372, test) |
|--:|--:|--:|
| 0.80 | ±2.2% | ±2.1% |
| 0.90 | ±1.6% | ±1.5% |

This means:

- **Differences below ±2% (≈ 7 images) cannot be told apart from noise.** That covers nearly every comparison in lessons 8 and 9, and the lr choice in PyTorch.
- All experiments use **one seed**. Another seed could flip the ordering.
- Differences that **are clearly real**: 150→299 px (+9 points), lr 0.0001 being too slow, lr 0.1 collapsing (PyTorch), and the effect of dropout and augmentation on the train–val gap.
- Validation is used to choose parameters, so val numbers are slightly optimistic. **Test** gives the final number. Test was evaluated twice (lessons 11 and 12) with the same model and the same result, and no modeling decision was made from it.

For stronger conclusions: repeat the experiments with 5 seeds and report mean ± standard deviation. Because the head trains from the cache, that costs only a few minutes.

---

## 20. Problems that occurred (and the fixes)

| Symptom | Cause | Fix |
|---|---|---|
| `AbortedError ... could not create a memory object` during 299 px extraction | Out of memory with batch 32 | `batch_size=8` for 299 px extraction (results unchanged) |
| Course code fails: `ImageDataGenerator` missing | Removed in Keras 3 | `image_dataset_from_directory` + augmentation layers |
| Warning "GPU support is not available on native Windows" | Normal: TF ≥ 2.11 has no GPU support on native Windows | Ignore it, we are CPU-only |
| Nonsense Xception prediction (`mixing_bowl 0.986`) | Forgot `preprocess_input` | Always use the same preprocessing as training |
| Warning `Skipping variable loading for optimizer` when loading a model | The model was loaded with a mismatched optimizer state | `load_model(..., compile=False)` then `compile(...)` again, and `save(..., include_optimizer=False)`. The warning disappeared and accuracy was unchanged |
| TensorFlow install takes ~10 min | Large packages (~2 GB in total) | One time only, be patient |

---

## 21. Time and space on your PC

| Task | Time |
|---|---|
| Install TensorFlow + tools | ~9 min 40 s |
| Install PyTorch CPU | ~2 min 40 s |
| Xception 150 px feature extraction (train + val) | 3.5 min (once) |
| Xception 299 px feature extraction (train + val + test) | 11 min (once) |
| lr / checkpoint / inner / dropout experiments (cache) | seconds to ~1 min each |
| Augmentation, full 150 px model, 10 epochs | 16.5 min |
| PyTorch, everything (extraction + 4 lr + final) | ~2–3 min (estimated from the log, not timed separately) |

Disk: `.venv` 2.3 GB, `cache` 38 MB, dataset 110 MB, full model ~85 MB.

---

## 22. Exercises

1. **Repeat with 5 seeds.** Rerun lessons 6 and 9 with different `seed_all(seed)` values and report mean ± standard deviation. Is dropout 0.2 really better than 0.0?
2. **Confusion matrix.** Compute it on the test set with the final model. Which classes get confused most often? (Guess: longsleeve vs shirt, or t-shirt vs shirt.) Compare with the class proportions in test.
3. **Class weights.** The classes are imbalanced (t-shirt 795 vs skirt 112). Try `class_weight` in `fit` and see whether recall for skirt/hat goes up.
4. **Fine-tuning.** Unfreeze the last few Xception layers with a tiny learning rate (1e-5). Estimate the time first: this cannot use the cache.
5. **Another model.** Swap Xception for `MobileNetV2` in Keras (224 px, ~1 min per epoch) and compare accuracy and speed.
6. **Homework project.** Apply the same pipeline to cats vs dogs.

---

## 23. Cheat sheet

```python
# data (Keras 3)
ds = keras.utils.image_dataset_from_directory("train", label_mode="categorical",
        class_names=CLASSES, image_size=(299, 299), batch_size=32)

# transfer learning model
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

| Term | Short meaning |
|---|---|
| Transfer learning | Reusing a trained model for a new task |
| Feature map | The output of one filter slid over the image |
| Global average pooling | Averaging each feature map into 1 number |
| Logits | Raw scores before softmax |
| Epoch | One full pass over the training data |
| Learning rate | Size of each weight update step |
| Dropout | Randomly switching off neurons during training |
| Augmentation | Random variations of training images |
| Checkpoint | Saving the model whenever it improves |
| Overfit | Train much better than validation |
