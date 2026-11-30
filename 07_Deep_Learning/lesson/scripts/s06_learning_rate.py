"""Lesson 6: mencari learning rate terbaik (0.0001, 0.001, 0.01, 0.1)."""
from common import *

SIZE, EPOCHS = 150, 10
Xtr, ytr = extract_features("train", SIZE)
Xva, yva = extract_features("validation", SIZE)

scores = {}
for lr in [0.0001, 0.001, 0.01, 0.1]:
    seed_all()
    model = make_head(learning_rate=lr)
    h = model.fit(Xtr, onehot(ytr), epochs=EPOCHS, batch_size=32,
                  validation_data=(Xva, onehot(yva)), verbose=0)
    scores[lr] = h.history

print(f"{'lr':>8} {'train_akhir':>12} {'val_akhir':>10} {'val_terbaik':>12} {'epoch_terbaik':>14} {'gap':>7}")
for lr, h in scores.items():
    best = int(np.argmax(h["val_accuracy"]))
    print(f"{lr:>8} {h['accuracy'][-1]:>12.3f} {h['val_accuracy'][-1]:>10.3f} "
          f"{max(h['val_accuracy']):>12.3f} {best + 1:>14} {gap(h):>7.3f}")

plot_curves(scores, "accuracy", "Train accuracy per learning rate", "06_lr_train.png")
plot_curves(scores, "val_accuracy", "Validation accuracy per learning rate", "06_lr_val.png")
