# Dataset

Image files are **not committed to git** (about 2.1 GB, 61,880 files). Only the metadata CSVs are tracked.
Download the images and place them following the layout below (they will be versioned with DVC later).

## Layout

```
dataset/
├── JMuBEN/                      # 60,213 images, single-label, 5 classes
│   ├── Cerscospora/   (7,681)
│   ├── Healthy/       (18,983)
│   ├── Leaf rust/     (8,336)
│   ├── Miner/         (16,978)
│   └── Phoma/         (6,571)
├── coffee-leaf-diseases/        # multi-label + segmentation masks
│   ├── train/images, train/masks   (1,264 images)
│   └── test/images,  test/masks    (400 images)
├── train_classes.csv            # id, miner, rust, phoma (multi-label) for coffee-leaf-diseases/train
├── test_classes.csv             # same for coffee-leaf-diseases/test
└── mask_colors.csv              # RGB colour of each mask class (background, leaf, miner, rust, phoma)
```

## Sources

- **JMuBEN** – Arabica coffee leaf images (Kenya), Mendeley Data:
  https://data.mendeley.com/datasets/t2r6rszp5c/1 (JMuBEN2: https://data.mendeley.com/datasets/tgv3zb82nd/1).
  Paper: Jepkoech et al. (2021), *Data in Brief*, https://pmc.ncbi.nlm.nih.gov/articles/PMC8165403/
- **coffee-leaf-diseases** – source link and license: TODO.

## Known issues (handled in the cleaning step)

- Class name typos: `Cerscospora` → Cercospora, `Leaf rust` → Rust.
- JMuBEN smaller classes were augmented → near-duplicate images; split by perceptual-hash groups to avoid leakage.
- coffee-leaf-diseases is multi-label (an image can have several diseases) and has no Cercospora class.
