"""Homework 8 (2026): kucing/curly vs straight hair, PyTorch CPU, semua sesuai homework.md."""
import json, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "data"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 10

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cpu")

NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
BIL = transforms.InterpolationMode.BILINEAR
eval_tf = transforms.Compose([transforms.Resize((200, 200), interpolation=BIL), transforms.ToTensor(), NORM])
aug_tf = transforms.Compose([
    transforms.Resize((200, 200), interpolation=BIL),
    transforms.RandomRotation(50, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1), interpolation=BIL),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), NORM])

train_ds = datasets.ImageFolder(DATA / "train", transform=eval_tf)
eval_ds = datasets.ImageFolder(DATA / "test", transform=eval_tf)
print("kelas:", train_ds.class_to_idx, "| train", len(train_ds), "| eval", len(eval_ds))

gen = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_ds, batch_size=20, shuffle=True, num_workers=0, generator=gen)
eval_loader = DataLoader(eval_ds, batch_size=20, shuffle=False, num_workers=0)


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)


model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)
n_params = sum(p.numel() for p in model.parameters())
print("Q2 total parameter:", n_params)


def run_epoch(loader, train):
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.float().unsqueeze(1).to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot_loss += loss.item() * len(y)
            correct += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def phase(name):
    h = {"train_loss": [], "train_accuracy": [], "evaluation_loss": [], "evaluation_accuracy": []}
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tl, ta = run_epoch(train_loader, True)
        el, ea = run_epoch(eval_loader, False)
        for k, v in zip(h, (tl, ta, el, ea)):
            h[k].append(v)
        print(f"[{name}] epoch {ep:2d}  train {tl:.4f}/{ta:.4f}  eval {el:.4f}/{ea:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    (OUT / f"history_{name}.json").write_text(json.dumps(h, indent=2))
    return h


hb = phase("baseline")
train_ds.transform = aug_tf          # hanya transform train yang diganti; model & optimizer sama
ha = phase("augmented")

print("\n=== JAWABAN ===")
print("Q1: nn.BCEWithLogitsLoss()")
print("Q2:", n_params)
print("Q3 median train_accuracy baseline :", round(float(np.median(hb["train_accuracy"])), 2))
print("Q4 std(ddof=0) train_loss baseline:", round(float(np.std(hb["train_loss"], ddof=0)), 3))
print("Q5 mean evaluation_loss augmented :", round(float(np.mean(ha["evaluation_loss"])), 3))
print("Q6 mean 5 terakhir eval_acc aug   :", round(float(np.mean(ha["evaluation_accuracy"][-5:])), 2))
