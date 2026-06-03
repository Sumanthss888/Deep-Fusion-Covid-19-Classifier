# 🧬 Multimodal Deep Fusion COVID-19 Classifier

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikitlearn-1.2%2B-f7931e.svg?style=for-the-badge&logo=scikitlearn)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

An end-to-end, medical AI framework that implements **multimodal late fusion** (uniting clinical metadata with deep convolutional features) and **Grad-CAM visual explainability** to identify COVID-19 from chest X-ray images.

---

## 🗺️ System Architecture

```mermaid
graph TD
    %% Inputs
    Image[Chest X-Ray Image] -->|Resize & Normalization| PreImage[Grayscale Tensor]
    Metadata[Demographics: Age & Sex] -->|Label Encoding| TabFeatures[Encoded Metadata]

    %% Deep Learning Backbone
    PreImage -->|ResNet-18 Backbone| ConvLayers[Feature Embedding: 512-D]
    ConvLayers -->|PCA Reduction| ReducedFeatures[PCA Image Embeddings: 50-D]
    ConvLayers -->|FC Head| GradCAM[Grad-CAM Heatmap Overlay]

    %% Late Fusion Classifier
    ReducedFeatures -->|Concatenation| FusedState[Fused Feature Space: 52-D]
    TabFeatures -->|Concatenation| FusedState
    
    %% Downstream Classifiers
    TabFeatures -->|Classifier A| TabRF[Tabular Random Forest]
    ConvLayers -->|Classifier B| ResNetHead[Image ResNet Head]
    FusedState -->|Classifier C| FusionRF[Multimodal Fusion Random Forest]

    %% Outputs
    TabRF --> OutputA[Tabular Probability]
    ResNetHead --> OutputB[Image Probability]
    FusionRF --> OutputC[Fused Diagnostic Output]

    style Image fill:#f9f,stroke:#333,stroke-width:2px
    style Metadata fill:#bbf,stroke:#333,stroke-width:2px
    style FusedState fill:#ff9,stroke:#333,stroke-width:2px
    style OutputC fill:#f96,stroke:#333,stroke-width:2px
```

---

## 📋 Table of Contents
- [📖 Project Overview](#-project-overview)
- [📂 Dataset Information](#-dataset-information)
- [📊 Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
- [🧠 Modality Breakdowns](#-modality-breakdowns)
  - [1. Tabular Baseline Model](#1-tabular-baseline-model)
  - [2. Deep Learning Image Model (ResNet-18)](#2-deep-learning-image-model-resnet-18)
  - [3. Explainability with Grad-CAM](#3-explainability-with-grad-cam)
  - [4. Late Fusion Model](#4-late-fusion-model)
- [📈 Performance Evaluation & Comparison](#-performance-evaluation--comparison)
- [💻 Installation & Usage](#-installation--usage)
- [🛠️ Technologies Used](#-technologies-used)

---

## 📖 Project Overview
In real-world clinical settings, radiologists do not make decisions based on an X-ray alone. They rely on a combination of **imaging findings** and **patient demographics/history** (such as age, biological sex, and preexisting conditions). 

This project simulates a clinical workflow by developing three distinct diagnostic systems:
1. **Tabular Classifier:** A demographic baseline using patient age and sex.
2. **Image Classifier:** A deep convolutional neural network based on a pre-trained ResNet-18 backbone modified to accept grayscale chest X-rays.
3. **Multimodal Deep Fusion Classifier:** A model that extracts high-level latent feature representations from the neural network, projects them onto a 50-dimensional PCA space, and concatenates them with demographic metadata to train a unified Random Forest classifier.

---

## 📂 Dataset Information
The chest X-ray images are sourced from the highly regarded **[COVID-19 Radiography Database](http://kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)** on Kaggle.
- **Normal Chest X-rays:** 1464 samples
- **COVID-19 Chest X-rays:** 536 samples
- **Clinical Metadata:** Synthesized using normal distributions centered around realistic epidemiological distributions (e.g. higher median age for positive COVID-19 cases) to demonstrate the deep fusion architecture.

---

## 📊 Exploratory Data Analysis (EDA)

Before training, the dataset was analyzed to confirm distribution balances, metadata correlations, and image quality. Below is the consolidated EDA dashboard showing class distributions, demographic distributions, a correlation matrix, and sample X-ray slices:

![Exploratory Data Analysis](plots/eda_plots.png)

---

## 🧠 Modality Breakdowns

### 1. Tabular Baseline Model
To establish a control baseline, we trained a Random Forest classifier strictly on patient age and sex. 
- **Methodology:** Split 80/20 train-test, balanced class weights, hyperparameter optimized.
- **Results:** Feature importance indicates age plays the dominant role in prediction compared to biological sex.

![Tabular RF Results](plots/tabular_rf_results.png)

---

### 2. Deep Learning Image Model (ResNet-18)
The core image classifier uses a modified **ResNet-18** architecture:
- **Grayscale Conversion:** The initial convolution layer (`conv1`) was modified to accept single-channel grayscale inputs instead of 3-channel RGB.
- **Transfer Learning:** Loaded pre-trained weights to speed up convergence.
- **Training Optimization:** Trained with a Cross-Entropy Loss function and the Adam optimizer for 8 epochs.

#### Training Performance:
![Image Model Training Curves](plots/resnet_training.png)

#### Evaluation Metrics (ROC & Precision-Recall):
![Image Model Evaluation](plots/resnet_roc_pr.png)

---

### 3. Explainability with Grad-CAM
To verify that the model is making diagnostic decisions based on clinical features (like lung opacities) rather than background noise, **Grad-CAM (Gradient-weighted Class Activation Mapping)** was applied. It tracks the gradients flowing into the final convolutional layer to highlight the most influential regions:

| Case 1 | Case 2 | Case 3 |
| :---: | :---: | :---: |
| ![Grad-CAM Case 1](plots/gradcam_sample_1.png) | ![Grad-CAM Case 2](plots/gradcam_sample_2.png) | ![Grad-CAM Case 3](plots/gradcam_sample_3.png) |

---

### 4. Late Fusion Model
The fusion classifier combines the clinical metadata and X-ray visual features:
1. **Feature Extraction:** The classification head (`fc`) of the trained ResNet-18 model is replaced with an `Identity` layer, yielding a **512-dimensional feature embedding** vector for each image.
2. **Dimensionality Reduction:** Principal Component Analysis (PCA) is applied to reduce the 512 embeddings to **50 components** while retaining 95%+ variance.
3. **Concatenation:** The 50 image features are joined with the 2 demographic features (`age`, `sex_enc`) to form a **52-dimensional fused feature space**.
4. **Classification:** A Random Forest classifier is trained on the fused feature space, using 5-fold grid search cross-validation to prevent overfitting.

---

## 📈 Performance Evaluation & Comparison

The final evaluation compares all three methodologies. The Multimodal Deep Fusion model outperforms the individual models, proving that combining imaging and clinical data yields a more robust diagnostic output.

### Accuracy Comparison
![Accuracy Comparison](plots/model_accuracy_comparison.png)

### Confusion Matrices
![Confusion Matrices](plots/confusion_matrices_comparison.png)

### Consolidated Metrics Comparison
![Consolidated Metrics](plots/final_metrics_comparison.png)

---

## 💻 Installation & Usage

### 1. Clone & Set Up Directory
```bash
git clone https://github.com/yourusername/deep-fusion-covid-classifier.git
cd deep-fusion-covid-classifier
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Project
- Place the dataset ZIP from Kaggle as `archive.zip` in the root directory.
- Open the Jupyter Notebook to step through the code:
```bash
jupyter notebook Deep_Fusion_COVID_19_Classifier.ipynb
```

---

## 🛠️ Technologies Used
- **PyTorch** & **Torchvision** (Deep Learning framework & Image processing)
- **Scikit-Learn** (Random Forest, PCA, Evaluation metrics, Grid search)
- **Matplotlib** & **Seaborn** (Advanced visualization dashboards)
- **PyTorch Grad-CAM** (Model explainability)
- **Pandas** & **NumPy** (Data preprocessing & manipulation)
