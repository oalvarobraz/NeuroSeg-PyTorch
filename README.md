# 🧠 NeuroSeg-PyTorch: Brain Tumor Segmentation

> **Status:** Completed ✅  
> **Model:** U-Net (Implemented from Scratch)  
> **Dice Score:** ~0.85 (Validation)  
> **Application:** Medical Segmentation on MRI Images

**NeuroSeg-PyTorch** is a Computer Vision project applied to the medical domain, implementing a **U-Net** neural network from scratch for automatic brain tumor segmentation in magnetic resonance imaging (MRI).

The system uses advanced Deep Learning techniques including **Mixed Precision Training**, **robust Data Augmentation** and **specialized loss functions** for medical segmentation, achieving competitive metrics on the LGG MRI Segmentation dataset.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)
![Medical](https://img.shields.io/badge/Medical-AI-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-success?style=for-the-badge)

---

## 🗂️ Project Structure

```text
neuroseg-pytorch/
│
├── data/
│   └── raw/                # Original MRI images
│
├── models/                 # Trained model checkpoints
│
├── src/
│   ├── model.py            # U-Net architecture
│   ├── dataset.py          # Custom Dataset for MRI
│   ├── train.py            # Training loop
│   ├── predict.py          # Inference script (CLI)
│   └── utils.py            # Helper functions
│
├── demo.ipynb              # Interactive visualization of results
│
├── requirements.txt        # Dependencies
│
└── README.md               # This file
```

---

## 🛠️ Technologies Used

### 🔹 Deep Learning

- **PyTorch:** Main Deep Learning framework
- **Torchvision:** Utilities and transforms
- **U-Net:** Architecture specialized in segmentation

### 🔹 Data Augmentation

- **Albumentations:** Advanced augmentation pipeline
- **Transforms:** Rotation, flip, brightness adjustment, Gaussian noise

### 🔹 Optimization

- **Mixed Precision (FP16):** Training acceleration with AMP
- **ReduceLROnPlateau:** Adaptive learning rate scheduler

### 🔹 Visualization & Analysis

- **Matplotlib:** Results visualization
- **OpenCV:** Image processing
- **Pandas:** Metrics analysis
- **Scikit-learn:** Evaluation metrics

---

## 🧠 About the Project

### 🔹 Motivation

Automatic segmentation of brain tumors in magnetic resonance images is a critical challenge in medicine. This project demonstrates how Deep Learning can help radiologists identify tumor regions accurately and quickly.

### 🔹 Clinical Application

**Benefits:**
- ⚡ Significant reduction in analysis time
- 🎯 Greater precision in tumor delineation
- 📊 Objective quantification of tumor volume
- 🔄 Monitoring of tumor progression over time

**Challenges:**
- Variability in tumor shapes and sizes
- Different MRI types (T1, T2, FLAIR)
- Artifacts and noise in the images
- Need for high precision (medical context)

---

## 📊 Dataset

### 🔹 LGG MRI Segmentation

The dataset contains magnetic resonance images of **low-grade gliomas** (Low-Grade Glioma - LGG).

**Characteristics:**
- 📷 **Total Images:** ~3,000 pairs (image + mask)
- 🎯 **Format:** TIFF (256x256 pixels)
- 🏥 **Source:** Public medical repositories
- ⚕️ **Annotation:** Binary masks segmented by specialists

**Classes:**
- `0` → Background (Healthy tissue)
- `1` → Tumor (Segmented region)

---

## 🏗️ U-Net Architecture

**U-Net** is a convolutional architecture specialized in segmentation, characterized by its "U" shape and skip connections.

### 🔹 Characteristics

```
                    ┌─────────────┐
                    │   Input     │
                    │  (256x256)  │
                    └──────┬──────┘
                           │
                ┌──────────▼──────────┐
                │   Encoder Path      │
                │   (Downsampling)    │
                │                     │
                │  Conv + ReLU + Pool │
                │  64 → 128 → 256 →   │
                │  512 → 1024         │
                └──────────┬──────────┘
                           │
                    ┌──────▼──────┐
                    │  Bottleneck │
                    └──────┬──────┘
                           │
                ┌──────────▼──────────┐
                │   Decoder Path      │
                │   (Upsampling)      │
                │                     │
                │  UpConv + Concat    │
                │  (Skip Connections) │
                │  1024 → 512 → 256   │
                │  → 128 → 64         │
                └──────────┬──────────┘
                           │
                    ┌──────▼──────┐
                    │   Output    │
                    │  (Sigmoid)  │
                    └─────────────┘
```

**Main Components:**
1. **Encoder:** Extracts features at multiple scales
2. **Bottleneck:** Most compact representation
3. **Decoder:** Reconstructs the segmentation
4. **Skip Connections:** Preserve spatial details

---

## 🎯 Training

### 🔹 Loss Function

The model uses a **combined loss** specialized for segmentation:

```python
total_loss = dice_loss + binary_cross_entropy_loss

# Where:
# - Dice Loss: Optimizes the Dice Score directly
# - BCE Loss: Penalizes pixel-wise classification
```

**Dice Loss:**
```
Dice = 2 * |X ∩ Y| / (|X| + |Y|)
Dice Loss = 1 - Dice
```

### 🔹 Data Augmentation

Robust pipeline implemented with **Albumentations**:

```python
augmentations = Compose([
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    RandomRotate90(p=0.5),
    RandomBrightnessContrast(p=0.3),
    GaussNoise(p=0.2),
    ElasticTransform(p=0.2),
])
```

**Rationale:**
- Increases dataset variability
- Simulates different acquisition conditions
- Prevents overfitting
- Improves generalization

### 🔹 Optimization

**Implemented Techniques:**
- ✅ **Mixed Precision (FP16):** ~2x faster training
- ✅ **Adam Optimizer:** Initial learning rate of 1e-4
- ✅ **ReduceLROnPlateau:** Reduces LR when the loss plateaus
- ✅ **Early Stopping:** Patience of 10 epochs
- ✅ **Gradient Clipping:** Prevents exploding gradients

---

## 📈 Results

The model achieved competitive metrics, demonstrating accurate segmentation capability.

### 🔹 Main Metrics

| Metric | Value | Status |
|---------|-------|--------|
| **Dice Score (Validation)** | **~0.85** | 🟢 Excellent |
| **IoU (Intersection over Union)** | ~0.74 | 🟢 Good |
| **Pixel Accuracy** | ~0.96 | 🟢 Excellent |
| **Precision** | ~0.87 | 🟢 Good |
| **Recall** | ~0.84 | 🟢 Good |

### 🔹 Clinical Interpretation

A **Dice Score of 0.85** means:
- ✅ High agreement between prediction and ground truth
- ✅ High agreement between predicted and ground-truth tumor masks (Dice = 2·|A∩B| / (|A|+|B|))
- ✅ Suitable for clinical assistance (with supervision)

**Qualitative Analysis:**
- ✅ Delineates the borders of large tumors well
- ✅ Identifies multiple tumor regions
- ⚠️ May struggle with very small tumors (<5mm)
- ⚠️ Requires validation on different MRI types

---

## ⚙️ How to Run

### 1️⃣ Clone the repository

```bash
git clone https://github.com/oalvarobraz/NeuroSeg-PyTorch.git
cd NeuroSeg-PyTorch
```

### 2️⃣ Install the dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Download the dataset

Go to [Kaggle - LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) and extract it into `data/raw/`

### 4️⃣ Train the model

```bash
python src/train.py
```

**Optional arguments:**
```bash
python src/train.py \
  --epochs 50 \
  --batch-size 16 \
  --lr 1e-4 \
  --device cuda
```

### 5️⃣ Run inference (CLI)

**Segment a specific image:**

```bash
python src/predict.py --image data/raw/sample_image.tif
```

**With visualization:**

```bash
python src/predict.py \
  --image data/raw/sample_image.tif \
  --output results/prediction.png \
  --visualize
```

### 6️⃣ Interactive visualization

Open the demo notebook:

```bash
jupyter notebook demo.ipynb
```

The notebook lets you:
- 📊 View predictions side by side with the ground truth
- 🎨 Compare multiple images
- 📈 Analyze per-image metrics
- 🔍 Inspect difficult cases

---

## 🎛️ Command-Line Arguments

### Train Script

| Argument | Description | Default |
|-----------|-----------|--------|
| `--epochs` | Number of epochs | `50` |
| `--batch-size` | Batch size | `16` |
| `--lr` | Initial learning rate | `1e-4` |
| `--device` | GPU or CPU | `cuda` |
| `--checkpoint` | Path to checkpoint | `None` |

### Predict Script

| Argument | Description | Default |
|-----------|-----------|--------|
| `--image` | Path to the MRI image | - |
| `--model` | Path to the model | `models/best.pth` |
| `--output` | Output file | `prediction.png` |
| `--visualize` | Show result | `False` |
| `--threshold` | Binarization threshold | `0.5` |

---

## 📦 Main Dependencies

```text
# Deep Learning
torch>=2.0.0
torchvision>=0.15.0

# Data Augmentation
albumentations>=1.3.0

# Image Processing
opencv-python>=4.8.0
pillow>=10.0.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# Utilities
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
tqdm>=4.66.0

# Jupyter
jupyter>=1.0.0
ipywidgets>=8.0.0
```

---

## 🧪 Prediction Example

### Input → Processing → Output

```
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   MRI Image     │  →   │   U-Net Model   │  →   │  Tumor Mask     │
│   (256x256)     │      │  (Segmentation) │      │   (Binary)      │
└─────────────────┘      └─────────────────┘      └─────────────────┘
```

**Visualization:**
```
Original MRI          Ground Truth          Prediction
┌───────────┐        ┌───────────┐        ┌───────────┐
│           │        │           │        │           │
│    🧠     │   →    │   🔴🔴    │   ≈    │   🔴🔴    │
│           │        │           │        │           │
└───────────┘        └───────────┘        └───────────┘
```

---

## 🚀 Roadmap: Next Steps

### 🔹 1. Advanced Architectures

- Implement **U-Net++** (nested U-Net)
- Test **Attention U-Net** (attention gates)
- Experiment with **TransUNet** (Transformer + U-Net)

### 🔹 2. Multi-Class Segmentation

- Expand to multiple classes (tumor core, edema, necrosis)
- BraTS dataset (Brain Tumor Segmentation)
- Loss functions for multi-class

### 🔹 3. Ensemble Methods

- Combine predictions from multiple models
- Test-Time Augmentation (TTA)
- Voting or averaging strategies

### 🔹 4. 3D Segmentation

- Move to full 3D volumes (not 2D slices)
- 3D U-Net with volumetric convolutions
- Greater spatial context

### 🔹 5. Clinical Deployment

- Web interface with **Streamlit** or **Gradio**
- Integration with PACS (Picture Archiving and Communication System)
- Validation by radiologists
- Regulatory certification (FDA, ANVISA)

---

## ✅ Key Takeaways

- **U-Net architecture:** Complete from-scratch implementation of a specialized architecture
- **Medical segmentation:** Challenges specific to medical images (noise, variability)
- **Specialized loss functions:** Dice Loss directly optimizes the metric of interest
- **Mixed Precision:** Significant training speed-up (2x faster)
- **Data Augmentation:** Crucial for generalization with limited medical datasets
- **Medical metrics:** Dice Score and IoU are the gold standard in medical segmentation

---

## 🎯 Conclusion

**NeuroSeg-PyTorch** successfully demonstrates the application of Deep Learning to **medical segmentation**, achieving a **Dice Score of 0.85** on magnetic resonance images.

**Achievements:**
- ✅ Complete from-scratch implementation of the U-Net architecture
- ✅ Optimized training pipeline with Mixed Precision
- ✅ Robust Data Augmentation for medical images
- ✅ Competitive metrics on the LGG MRI dataset

**Potential Impact:**
- 🏥 Assisting radiologists in exam analysis
- ⚡ Reduced diagnosis time
- 📊 Objective tumor quantification
- 🔬 Foundation for oncology research

This project serves as a solid foundation for **computer-aided medical diagnosis** systems, with potential for expansion to other types of segmentation and imaging modalities.

---

## 📌 Author

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Project developed for **study, research and professional portfolio purposes in Deep Learning applied to medicine**.

---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for more details.

⚠️ **Important Notice:** This project is for educational and research purposes only. It must not be used for real medical diagnosis without clinical validation and regulatory approval.

---

## 🙏 Acknowledgments

- **Kaggle:** LGG MRI Segmentation dataset
- **PyTorch Team:** An exceptional framework
- **Albumentations:** A powerful augmentation library
- **Open Source Medical Community:** For sharing knowledge about AI in medicine
- **Ronneberger et al.:** For the original U-Net architecture (2015)
