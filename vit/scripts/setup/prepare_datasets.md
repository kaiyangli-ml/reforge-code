# Dataset Preparation

The REFORGE ViT release supports three task suites for ViT-B/32 and ViT-L/14:

```text
8tasks:
  Cars, DTD, EuroSAT, GTSRB, MNIST, RESISC45, SVHN, SUN397

14tasks:
  8tasks + STL10, OxfordIIITPet, Flowers102, CIFAR100, PCAM, FER2013

20tasks:
  14tasks + CIFAR10, Food101, FashionMNIST, RenderedSST2, EMNIST, KMNIST
```

Set a dataset root when you do not want to use the default `./datasets`:

```bash
export REFORGE_DATA_ROOT=/path/to/datasets
```

Then verify any config:

```bash
python scripts/setup/verify_datasets.py --config configs/vit_b_32/20tasks/free_pretrained.yaml
```

## One-Command Path

The normal entry scripts call dataset preparation automatically. A setup-only
check is:

```bash
bash scripts/setup/prepare_datasets.sh --config configs/vit_b_32/20tasks/free_pretrained.yaml
```

The script reuses a compatible dataset directory when available; otherwise it
downloads public datasets and applies the included split specifications, mirrored at:

```text
https://huggingface.co/datasets/bmmv-9x2q7/bmm-vit-datasets
```

That HF dataset repo contains metadata only, not raw images.

## What The Setup Script Does

`scripts/setup/prepare_datasets.sh` is intentionally conservative:

1. It first runs `verify_datasets.py` against `REFORGE_DATA_ROOT` or `./datasets`.
2. If something is missing and `--from-legacy /path/to/datasets` is provided,
   it stages matching dataset directories into `./datasets`.
3. If `REFORGE_LEGACY_SOURCE_ROOT=/path/to/iso-merging` is set, it may stage from
   `$REFORGE_LEGACY_SOURCE_ROOT/datasets` when available.
4. Staging uses symlinks by default, so it is fast and does not duplicate large
   data. Pass `--copy` when preparing a standalone tree.
5. If staging is not enough, it runs `prepare_public_datasets.py` to download
   public datasets and materialize the required folders.
6. It verifies again and exits before any experiment starts if required folders
   are still missing.

Conceptually this means:

```text
/path/to/source_datasets/<dataset>  ->  ./datasets/<dataset>
```

## Dataset Resources And Processing

The loaders use the dataset layouts listed below. The critical
point is not just downloading archives: `DTD`, `EuroSAT`, `RESISC45`, and
`SUN397` are materialized as the ImageFolder or split-file layouts consumed by
the loaders.

| Dataset | Raw resource | Required processed layout | Processing used here |
| --- | --- | --- | --- |
| Cars | Stanford Cars original archives; fallback `tanganke/stanford_cars` | Preferred local tree: `stanford_cars/devkit/`, `stanford_cars/cars_train/`, `stanford_cars/cars_test/`, `stanford_cars/cars_test_annos_withlabels.mat` | The loader tries local Stanford Cars first. If unavailable, it uses the HF fallback. |
| DTD | Official VGG archive `dtd-r1.0.1.tar.gz` | `dtd/train/<class>/...`, `dtd/val/<class>/...` | Official split1: `train1+val1` become train, `test1` becomes val. |
| EuroSAT | Official EuroSAT zip; fallback `torchgeo/eurosat` archive | `EuroSAT_splits/{train,val,test}/<class>/...` | The included `eurosat_split.csv` materializes the 80/10/10 split. |
| GTSRB | TorchVision-compatible public archives | `gtsrb/GTSRB/Training/`, `gtsrb/GTSRB/Final_Test/Images/`, `gtsrb/GT-final_test.csv` | TorchVision-compatible downloader extracts the expected layout. |
| MNIST | TorchVision MNIST resources | `MNIST/raw/` | TorchVision download. |
| RESISC45 | Public HF mirror `timm/resisc45` | `resisc45/NWPU-RESISC45/<class>/...`, `resisc45/resisc45-train.txt`, `resisc45/resisc45-test.txt` | The script sorts each HF split by class and original `image_id`, then writes the legacy split filenames used by the paper protocol. |
| SVHN | TorchVision SVHN `.mat` files | `svhn/train_32x32.mat`, `svhn/test_32x32.mat` | TorchVision download. |
| SUN397 | Public HF mirror `tanganke/sun397` | `sun397_partition1/train/<class>/...`, `sun397_partition1/val/<class>/...` | Official partition 1: 50 train and 50 test images per class. Test is materialized as `val` to match the existing loader and paper protocol. |
| STL10 | Official STL10 binary archive, with a stable mirror fallback | `stl10/stl10_binary/train_X.bin`, `stl10/stl10_binary/test_X.bin` | The setup script downloads `stl10_binary.tar.gz`, verifies MD5, and extracts the official TorchVision-compatible train/test files. |
| OxfordIIITPet | TorchVision Oxford-IIIT Pet resources | `OxfordIIITPet/oxford-iiit-pet/images`, `OxfordIIITPet/oxford-iiit-pet/annotations` | TorchVision download. |
| Flowers102 | TorchVision Flowers102 resources | `flowers102/flowers-102/` | TorchVision download. |
| CIFAR100 | TorchVision CIFAR-100 archive | `cifar-100-python/train`, `cifar-100-python/test`, `cifar-100-python/meta` | TorchVision download. |
| PCAM | Official PatchCamelyon Zenodo record | `PCAM/pcam/camelyonpatch_level_2_split_{train,test}_{x,y}.h5` | The setup script downloads the official `.h5.gz` archives, verifies the TorchVision MD5 checksums, and decompresses them locally. |
| FER2013 | Public HF dataset repo `Jeneral/fer-2013` | Optional local `FER2013/` | The loader downloads the repo's `train.pt` and `test.pt` records directly, so it does not depend on HF dataset scripts. |
| CIFAR10 | TorchVision CIFAR-10 archive | `cifar-10-batches-py/data_batch_1`, `cifar-10-batches-py/test_batch`, `cifar-10-batches-py/batches.meta` | TorchVision download. |
| Food101 | TorchVision Food101 resources | `food101/food-101/images`, `food101/food-101/meta` | TorchVision download. |
| FashionMNIST | TorchVision FashionMNIST resources | `FashionMNIST/FashionMNIST/raw/` | TorchVision download. |
| RenderedSST2 | TorchVision RenderedSST2 resources | `RenderedSST2/rendered-sst2/` | TorchVision download. |
| EMNIST | TorchVision EMNIST resources; fallback `ernestchu/emnist-digits` | `EMNIST/EMNIST/raw/` | TorchVision downloads the official EMNIST digits files. The fallback is a script-free HF parquet mirror. |
| KMNIST | Public HF fallback `tanganke/kmnist` | Optional local `KMNIST/KMNIST/raw/` | The loader uses the HF fallback when local files are unavailable. |

## Expected Tree

After preparing the 20-task suite, the root contains at least:

```text
datasets/
  dtd/
  EuroSAT_splits/
  gtsrb/
  MNIST/raw/
  resisc45/
  svhn/
  sun397/
  stl10/stl10_binary/
  OxfordIIITPet/oxford-iiit-pet/
  flowers102/flowers-102/
  cifar-100-python/
  PCAM/pcam/
  cifar-10-batches-py/
  food101/food-101/
  FashionMNIST/FashionMNIST/raw/
  RenderedSST2/rendered-sst2/
  EMNIST/EMNIST/raw/
```

Cars, FER2013, and KMNIST may be absent locally when their public
Hugging Face fallbacks are available.
