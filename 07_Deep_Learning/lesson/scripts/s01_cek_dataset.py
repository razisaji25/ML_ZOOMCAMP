"""Lesson 1: pastikan dataset clothing-dataset-small ada dan lengkap."""
from common import DATA, CLASSES

for split in ["train", "validation", "test"]:
    total = 0
    print(f"\n[{split}]")
    for c in CLASSES:
        n = len(list((DATA / split / c).glob("*.jpg")))
        total += n
        print(f"  {c:<11} {n:>4}")
    print(f"  TOTAL       {total:>4}")
