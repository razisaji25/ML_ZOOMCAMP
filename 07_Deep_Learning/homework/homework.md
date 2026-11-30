## Homework 8: Neural Networks and Deep Learning

(Salinan soal asli ML Zoomcamp 2026, diringkas pada bagian yang tidak memengaruhi jawaban: contoh post media sosial dihapus.)

In this homework we build a small PyTorch model that classifies curly and straight hair. The 2026 reference setup freezes the dataset, framework versions, architecture, split, random seed, and evaluation procedure.

## Dataset

```bash
wget https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip
sha256sum data.zip
unzip -q data.zip
```

Checksum must be:

```text
9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67  data.zip
```

1,002 image files; one GIF is ignored by `ImageFolder`, so 1,001 images are used:

| Split | Curly | Straight | Total |
| --- | ---: | ---: | ---: |
| Train | 410 | 390 | 800 |
| Held-out evaluation | 103 | 98 | 201 |

`ImageFolder` assigns `curly=0`, `straight=1`. Do not create another random split and do not augment the held-out evaluation images.

## Environment

Reference: Python 3.11, CPU wheels `torch==2.9.0+cpu`, `torchvision==0.24.0+cpu`, `numpy==2.3.3`, `Pillow==11.3.0`. Report the CPU run for the numeric questions.

## Reproducibility rules

```python
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cpu")
```

`num_workers=0` for both loaders; training loader has its own `torch.Generator().manual_seed(SEED)`, `batch_size=20`, `shuffle=True`. Evaluation loader: `batch_size=20`, `shuffle=False`.

## Model and preprocessing

Transform (train baseline and evaluation): `Resize((200,200), BILINEAR)`, `ToTensor()`, `Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])`.

```python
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
```

The model returns logits; no sigmoid inside the model. `criterion = nn.BCEWithLogitsLoss()`, `optimizer = SGD(lr=0.002, momentum=0.8)`.

## Question 1 — loss and output contract

Which loss matches the model above? `MSELoss` / `BCEWithLogitsLoss` / `CrossEntropyLoss` / `CosineEmbeddingLoss`.

## Question 2 — parameter count

Total trainable parameters (with biases)? `896` / `11214912` / `15896912` / `20073473`.

## Training metrics

10 epochs with the baseline transform. Each epoch evaluate the held-out split with `model.eval()` and `torch.no_grad()`. Save `history_baseline.json` with `train_loss`, `train_accuracy`, `evaluation_loss`, `evaluation_accuracy`. Accuracy uses `torch.sigmoid(logits) >= 0.5`. Average over examples, not batches.

## Question 3 — baseline accuracy

Median of `train_accuracy` in `history_baseline.json`, 2 decimals. Tolerance 0.05.

## Question 4 — baseline loss

Population std (`np.std(values, ddof=0)`) of `train_loss` in `history_baseline.json`, 3 decimals. Tolerance 0.02.

## Data augmentation

Same model and optimizer (do not recreate). Replace only the training transform with: `Resize((200,200), BILINEAR)`, `RandomRotation(50, NEAREST)`, `RandomResizedCrop(200, scale=(0.9,1.0), ratio=(0.9,1.1), BILINEAR)`, `RandomHorizontalFlip()`, `ToTensor()`, `Normalize(...)`. Train 10 additional epochs; write only those ten epochs to `history_augmented.json`. Evaluation stays unchanged.

## Question 5 — augmented evaluation loss

Mean of `evaluation_loss` in `history_augmented.json`, 3 decimals. Tolerance 0.02.

## Question 6 — augmented evaluation accuracy

Mean of the last five values of `evaluation_accuracy` in `history_augmented.json`, 2 decimals. Tolerance 0.05.

## Learning in Public

Short post/screenshot/training-curve with `#mlzoomcamp`, tag Alexey Grigorev or DataTalksClub. Do not publish private images or secrets.

## Submit

<https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw08> — include the two history JSON files or a link to the notebook/script.
