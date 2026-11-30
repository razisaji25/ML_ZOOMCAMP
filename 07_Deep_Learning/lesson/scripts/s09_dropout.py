"""Lesson 9: dropout 0.0 / 0.2 / 0.5 / 0.8, dilatih 30 epoch."""
from common import *

SIZE, EPOCHS = 150, 30
Xtr, ytr = extract_features("train", SIZE)
Xva, yva = extract_features("validation", SIZE)

scores = {}
for dr in [0.0, 0.2, 0.5, 0.8]:
    seed_all()
    model = make_head(learning_rate=0.001, size_inner=100, droprate=dr)
    h = model.fit(Xtr, onehot(ytr), epochs=EPOCHS, batch_size=32,
                  validation_data=(Xva, onehot(yva)), verbose=0)
    scores[dr] = h.history
    v = np.array(h.history["val_accuracy"])
    print(f"droprate={dr:<4} train_akhir={h.history['accuracy'][-1]:.3f}  val_akhir={v[-1]:.3f}  "
          f"val_terbaik={v.max():.3f} (epoch {v.argmax() + 1})  rata2_val_10_epoch_terakhir={v[-10:].mean():.3f}  "
          f"gap={gap(h.history):.3f}")

plot_curves(scores, "val_accuracy", "Validation accuracy per droprate (30 epoch)", "09_dropout_val.png",
            ylim=(0.75, 0.9))
plot_curves(scores, "accuracy", "Train accuracy per droprate (30 epoch)", "09_dropout_train.png")
