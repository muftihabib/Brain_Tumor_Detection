# Brain Tumor MRI Classification Using Multiple Deep Learning Models

A deep learning project for classifying brain MRI images into four different categories using transfer learning with multiple pre-trained convolutional neural networks.

The project compares four popular deep learning architectures:

- EfficientNetB0
- MobileNetV2
- ResNet50
- DenseNet121

The goal is to evaluate and compare these models using metrics such as Accuracy, Precision, Recall, and F1 Score and identify the best-performing model.

---

## 🔗 Live Demo

**Try it in your browser: https://muftihabib.github.io/Brain_Tumor_Detection/**

Upload a brain MRI slice and the model returns the predicted class, the probability of each class and a Grad-CAM heat-map showing which regions influenced the result.

- Runs entirely in your browser (GitHub Pages + ONNX Runtime Web). Your image is **never uploaded** to any server.
- The first visit downloads the model (about 90 MB), so please wait until the page says "Model ready."

> **Disclaimer:** this is a student research project, not a medical device. Predictions can be wrong, especially for scan types or sources that differ from the training data (for example T2 or FLAIR scans). Never use it for diagnosis or treatment decisions.

---

## Project Overview

Brain tumors are abnormal growths of cells in the brain that can be difficult to identify accurately.

This project uses brain MRI images and deep learning-based image classification to classify MRI scans into four categories:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

Instead of relying on a single deep learning architecture, multiple pre-trained models are trained and evaluated on the same dataset.

The performance of the models is then compared to determine which architecture performs best for this dataset.

---

## Classes

The model classifies MRI images into:

| Class | Description |
|---|---|
| Glioma | Glioma brain tumor |
| Meningioma | Meningioma brain tumor |
| No Tumor | MRI image without tumor |
| Pituitary | Pituitary tumor |

---

## Dataset

The dataset contains **7,200 MRI images**.

### Dataset Distribution

| Dataset | Images |
|---|---:|
| Training | 5,600 |
| Validation | 1,120 |
| Testing | 1,600 |
| Total | 7,200 |

### Training Dataset

Each class contains approximately 1,400 images:

```text
Training/
├── glioma/
│   └── 1400 images
├── meningioma/
│   └── 1400 images
├── notumor/
│   └── 1400 images
└── pituitary/
    └── 1400 images
```

---

## Results

Four ImageNet-pretrained models were first trained with a frozen backbone (Keras), then ResNet50 was fine-tuned end-to-end with PyTorch using heavy augmentation (random crops, rotation, brightness/contrast/gamma, noise, intensity inversion) and flip test-time augmentation.

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| **ResNet50, fine-tuned (used in the app)** | **96.3%** | **0.963** |
| ResNet50 (frozen backbone) | 89.2% | 0.889 |
| MobileNetV2 | 86.0% | 0.857 |
| DenseNet121 | 84.1% | 0.835 |
| EfficientNetB0 | 82.1% | 0.812 |

Evaluated on the 1,600 held-out test images. Per-class recall of the final model: Glioma 90%, Meningioma 98%, No Tumor 100%, Pituitary 97.5%. Full report: `results/torch_resnet50_report.txt`.

---

## Run Locally

```bash
pip install -r requirements.txt
python app/server.py          # then open http://127.0.0.1:5000
```

On Windows you can also double-click `run_app.bat`.

## Project Structure

| Path | Purpose |
|---|---|
| `Detection.ipynb` | Original notebook: trains and compares the four Keras models |
| `train_torch.py` | GPU fine-tuning of ResNet50 (final model) |
| `export_onnx.py` | Exports the model to ONNX for the browser demo |
| `app/` | Flask web app (local server with Grad-CAM) |
| `docs/` | Static GitHub Pages site with the in-browser model |
| `models/`, `results/` | Trained weights and evaluation reports |
