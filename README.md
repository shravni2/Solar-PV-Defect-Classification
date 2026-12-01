# Solar PV Cell Defect Classification using Deep Learning

A comparative study of convolutional neural networks for classifying defects in photovoltaic (PV) cells using electroluminescence (EL) images. This project explores the trade-off between classification performance, model size and computational efficiency for automated solar cell inspection.

The notebook is a partial research replication and comparative extension of existing work on CNN-based PV defect classification. It implements a SqueezeNet baseline and evaluates three additional architectures under a shared data and evaluation pipeline.

**Author:** Shravni Kale

## Dataset

The [ELPV dataset](https://github.com/zae-bayern/elpv-dataset) contains 2,624 grayscale images of monocrystalline and polycrystalline solar cells, extracted from 44 PV modules. The original 300 × 300 pixel images are annotated with defect probabilities.

| Class ID | Defect probability | Class | Images |
| --- | --- | --- | ---: |
| 0 | 0 | Non-defected | 1,508 |
| 1 | 1/3 | Possibly normal | 295 |
| 2 | 2/3 | Possibly defected | 106 |
| 3 | 1 | Defected | 715 |

The notebook uses a stratified 70:15:15 split: 1,836 training, 394 validation and 394 test images. The dataset is downloaded from its official repository during execution and is not required to be committed to this repository.

## Models

| Architecture | Training approach | Parameters |
| --- | --- | ---: |
| SqueezeNet 1.1 | Pretrained, all layers trainable | 724,548 |
| EfficientNetV2-S | Pretrained, feature extractor frozen | 20,182,612 |
| ConvNeXt-Tiny | Pretrained, feature extractor frozen | 27,823,204 |
| FasterNet-T0 | Pretrained, all layers trainable | 2,629,624 |

All models are adapted to predict four classes. SqueezeNet, EfficientNetV2-S and ConvNeXt-Tiny are loaded through Torchvision; FasterNet-T0 is loaded through timm.

## Methodology

1. Load the ELPV annotations and verify image paths, dimensions, labels and class distribution.
2. Convert defect probabilities into four categorical labels and create stratified dataset splits.
3. Convert grayscale images to RGB, resize to 224 × 224 and normalize. Apply random horizontal/vertical flips, rotation and translation to training images only.
4. Compute balanced class weights from the training set to address class imbalance.
5. Train pretrained CNNs using weighted cross-entropy loss and the Adam optimizer, retaining the best validation-loss checkpoint.
6. Evaluate all four models on the same held-out test set using accuracy, macro precision, macro recall, macro F1, multiclass ROC-AUC, confusion matrices and runtime.
7. Compare performance and generate training curves, ROC curves, CSV reports and sample-image predictions.

### Training configuration

| Setting | Value |
| --- | --- |
| Input size | 224 × 224 × 3 |
| Batch size | 32 |
| Maximum epochs | 30 |
| Early stopping patience | 7 epochs |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Class-weighted cross-entropy |
| Random seed | 42 |
| Recorded hardware | NVIDIA Tesla T4 (Google Colab) |

## Experimental Results

The following results are taken from the saved notebook outputs, not from the reference paper. Precision, recall and F1 are macro-averaged; ROC-AUC is macro-averaged one-vs-rest.

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | ROC-AUC (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SqueezeNet | 59.14 | 47.74 | 52.00 | **46.86** | **79.75** |
| EfficientNetV2-S | 44.42 | 42.67 | 48.94 | 38.32 | 72.44 |
| ConvNeXt-Tiny | **61.17** | **48.50** | 45.64 | 45.80 | 78.19 |
| FasterNet-T0 | 52.28 | 45.93 | **52.51** | 43.25 | 78.98 |

### Computational performance

| Model | Training time (min) | Test-set inference time (s) |
| --- | ---: | ---: |
| SqueezeNet | 5.32 | 2.0215 |
| EfficientNetV2-S | 8.42 | 1.8054 |
| ConvNeXt-Tiny | 6.81 | 2.0412 |
| FasterNet-T0 | **2.54** | **1.6720** |

The inference timings represent the full test-loader evaluation loop (394 images), including data loading and prediction collection, rather than single-image latency.

### Key findings

- ConvNeXt-Tiny achieved the highest test accuracy (61.17%).
- SqueezeNet achieved the highest macro F1 and ROC-AUC while having the fewest parameters.
- FasterNet-T0 had the shortest recorded training and inference times.
- The largest models did not consistently outperform the smaller architectures. The different freezing strategies and imbalanced labels are important factors when interpreting this comparison.

## Repository Structure

```text
.
├── solar_cell_pv.ipynb    # Data preparation, training and evaluation
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

## Installation and Usage

### Google Colab (recommended)

1. Open [Google Colab](https://colab.research.google.com/) and upload `solar_cell_pv.ipynb`.
2. Select **Runtime > Change runtime type > GPU** (if available).
3. Run the notebook cells in order. The notebook includes package installation and dataset download commands.

### Local execution

Install Python, Git and a compatible PyTorch/Torchvision pair. A CUDA-enabled GPU is recommended; use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) if a specific CUDA build is needed. The recorded run used PyTorch 2.11.0+cu128.

From the repository directory:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and launch the notebook:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook solar_cell_pv.ipynb
```

Internet access is required to download the dataset and pretrained model weights. The notebook clones the dataset into `elpv-dataset/`; skip the clone cell if that directory already exists. The exploratory `find`/`head` shell commands are written for a Linux/Colab environment and can be skipped on Windows. If DataLoader multiprocessing causes issues, set `num_workers=0` in both DataLoader setup cells. CPU execution is supported but is likely slower.

## Generated Outputs

Running the notebook generates:

- `elpv_clean_metadata.csv` and `elpv_4class_metadata.csv`
- `ELPV_CNN_Model_Comparison.csv` and `ELPV_Final_CNN_Comparison.csv`
- `ELPV_training_histories.pkl`
- `squeezenet_elpv.pth`, `efficientnetv2s_elpv.pth`, `convnext_tiny_elpv.pth`, `fasternet_t0_elpv.pth`
- Inline training curves, confusion matrices, ROC curves and model comparison plots

Model weights and datasets can be large and are best kept out of Git history unless specifically needed. The notebook also creates `ELPV_results/` subdirectories at the end, but does not move the saved files into them.

## Replication Scope and Limitations

This is an independent academic implementation, not the original paper's official code. The likely source paper is listed below based on matching architecture names in the notebook; the notebook does not contain a full bibliographic reference. The original LwNet and GoogleNet architectures are not implemented here, and an exact reproduction of the paper's experimental protocol or reported metrics has not been established.

The results are from a single recorded run using an image-level split rather than a module-level split. They do not establish generalization to entirely unseen PV modules. Class imbalance, different trainable parameter counts, hardware and package versions may affect the results. A useful next step would be module-level evaluation where module identifiers are available, multiple random seeds and a comparison under consistent fine-tuning strategies.

## References and Acknowledgements

- Likely replication reference: [Classification of anomalies in electroluminescence images of solar PV modules using CNN-based deep learning](https://www.sciencedirect.com/science/article/pii/S0038092X24004985), *Solar Energy*, 2024.
- Deitsch et al. (2019). [Automatic classification of defective photovoltaic module cells in electroluminescence images](https://doi.org/10.1016/j.solener.2019.02.067). *Solar Energy*, 185, 455–468.
- Buerhop-Lutz et al. (2018). [A benchmark for visual identification of defective solar cells in electroluminescence imagery](https://doi.org/10.4229/35thEUPVSEC20182018-5CV.3.15).
- [Official ELPV dataset and citation information](https://github.com/zae-bayern/elpv-dataset).

The ELPV images are distributed under CC BY-NC-SA 4.0 and the dataset's accompanying source code under Apache 2.0. Refer to the upstream repository for its licensing conditions. Pretrained model weights belong to their respective providers.
