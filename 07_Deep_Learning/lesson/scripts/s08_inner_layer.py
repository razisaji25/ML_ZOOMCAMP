"""Lesson 8: menambah inner dense layer (ReLU) dan mencoba ukuran 10 / 100 / 1000."""
from common import *

SIZE, EPOCHS = 150, 10
Xtr, ytr = extract_features("train", SIZE)
Xva, yva = extract_features("validation", SIZE)

scores = {}
for size in [None, 10, 100, 1000]:
    seed_all()
    model = make_head(learning_rate=0.001, size_inner=size)
    h = model.fit(Xtr, onehot(ytr), epochs=EPOCHS, batch_size=32,
                  validation_data=(Xva, onehot(yva)), verbose=0)
    scores["tanpa inner" if size is None else size] = h.history
    print(f"inner={str(size):>5}  parameter head={model.count_params():>9,}  "
          f"val_terbaik={max(h.history['val_accuracy']):.3f}  val_akhir={h.history['val_accuracy'][-1]:.3f}  "
          f"gap={gap(h.history):.3f}")

plot_curves(scores, "val_accuracy", "Validation accuracy per ukuran inner layer", "08_inner_val.png")
