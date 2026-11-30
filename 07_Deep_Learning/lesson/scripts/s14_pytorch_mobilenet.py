"""Lesson 14: versi PyTorch (MobileNetV2, 224px) - ringan untuk CPU.
Sama seperti Keras: base beku -> fitur dihitung SEKALI -> head dilatih dengan loop manual."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "clothing-dataset-small"
OUT = ROOT / "outputs"
SIZE, SEED = 224, 42
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "| torch", torch.__version__, "| threads:", torch.get_num_threads())

tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # statistik ImageNet
])

base = models.mobilenet_v2(weights="IMAGENET1K_V1")
base.eval()
for p in base.parameters():
    p.requires_grad = False          # bekukan (= base_model.trainable = False)


@torch.no_grad()
def features(split):
    ds = datasets.ImageFolder(DATA / split, transform=tf)   # kelas diurutkan abjad = urutan CLASSES Keras
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    xs, ys, t0 = [], [], time.time()
    for x, y in dl:
        f = base.features(x)                                 # (B, 1280, 7, 7)
        xs.append(f.mean(dim=(2, 3)))                        # global average pooling -> (B, 1280)
        ys.append(y)
    X, y = torch.cat(xs), torch.cat(ys)
    print(f"  {split}: {tuple(X.shape)} dalam {time.time() - t0:.0f} dtk")
    return X, y, ds.classes


Xtr, ytr, classes = features("train")
Xva, yva, _ = features("validation")
Xte, yte, _ = features("test")
print("kelas:", classes)


class Head(nn.Module):
    def __init__(self, inner=100, droprate=0.2, n=10):
        super().__init__()
        self.inner, self.relu, self.drop = nn.Linear(1280, inner), nn.ReLU(), nn.Dropout(droprate)
        self.out = nn.Linear(inner, n)                       # logits, tanpa softmax

    def forward(self, x):
        return self.out(self.drop(self.relu(self.inner(x))))


def evaluate(model, X, y, crit):
    model.eval()                                             # dropout nonaktif
    with torch.no_grad():
        out = model(X)
        return crit(out, y).item(), (out.argmax(1) == y).float().mean().item()


def train(lr, epochs=20, inner=100, droprate=0.2, save=None):
    torch.manual_seed(SEED)
    model, crit = Head(inner, droprate), nn.CrossEntropyLoss()   # CrossEntropyLoss = softmax + loss
    opt = optim.Adam(model.parameters(), lr=lr)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=32, shuffle=True)
    best, hist = 0.0, []
    for ep in range(epochs):
        model.train()                                        # dropout aktif
        for xb, yb in dl:
            opt.zero_grad()                                  # bersihkan gradien batch sebelumnya
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        _, tr = evaluate(model, Xtr, ytr, crit)
        vl, va = evaluate(model, Xva, yva, crit)
        hist.append((tr, va))
        if save and va > best:                               # checkpoint manual
            best = va
            torch.save(model.state_dict(), save)
    return model, hist


print("\n--- cari learning rate (20 epoch, inner=100, dropout=0.2) ---")
print(f"{'lr':>8} {'train_akhir':>12} {'val_akhir':>10} {'val_terbaik':>12}")
for lr in [0.0001, 0.001, 0.01, 0.1]:
    _, h = train(lr)
    print(f"{lr:>8} {h[-1][0]:>12.3f} {h[-1][1]:>10.3f} {max(v for _, v in h):>12.3f}")

print("\n--- model akhir lr=0.001 dengan checkpoint ---")
ckpt = OUT / "mobilenet_head_best.pth"
t0 = time.time()
model, h = train(0.001, epochs=20, save=ckpt)
print(f"latih head 20 epoch: {time.time() - t0:.1f} dtk")
best = Head(); best.load_state_dict(torch.load(ckpt)); best.eval()
crit = nn.CrossEntropyLoss()
print("val  accuracy (checkpoint terbaik): %.3f" % evaluate(best, Xva, yva, crit)[1])
print("TEST accuracy (checkpoint terbaik): %.3f" % evaluate(best, Xte, yte, crit)[1])
