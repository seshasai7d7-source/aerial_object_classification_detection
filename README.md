# Aerial Object Classification & Detection

A deep learning project that classifies aerial images into **Bird** or **Drone** categories using TensorFlow and Keras. The project compares a Custom Convolutional Neural Network (CNN) with MobileNetV2 transfer learning and provides an interactive Streamlit application for image classification.

> **Project status:** Bird vs Drone image classification is implemented. YOLOv8 object detection is a proposed future extension and has not yet been implemented.

## Project Overview

The objective is to explore how deep learning and computer vision can distinguish birds from drones in aerial imagery.

Two classification approaches are developed and evaluated:

- **Custom CNN:** A convolutional neural network trained from scratch.
- **MobileNetV2:** A transfer learning model using pretrained ImageNet weights.

An interactive Streamlit application allows users to upload an image, select a model, and compare predictions from both models.

## Model Performance

Both models were evaluated using the same 214-image test dataset.

| Model | Test Accuracy | Test Loss | Approach |
|---|---:|---:|---|
| MobileNetV2 | **97.66%** | 0.0583 | Transfer Learning |
| Custom CNN | 78.50% | 0.4751 | Trained from Scratch |

### Results and Observations

- MobileNetV2 achieved higher test accuracy than the Custom CNN.
- Transfer learning provided a strong starting point for this classification task.
- The Custom CNN demonstrates the implementation of a convolutional neural network without a pretrained backbone.
- These results reflect performance on the project's test split and do not guarantee equivalent performance on unseen real-world imagery.

## Dataset

The classification dataset contains **3,318 images** divided into two classes: Bird and Drone.

| Dataset Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 120 | 94 | 214 |
| **Total** | **1,751** | **1,567** | **3,318** |

The original dataset brief specified 215 test images. The downloaded dataset contains 214, with one fewer Bird image than expected. No image was duplicated or artificially added to compensate.

### Dataset Preparation

- RGB image loading.
- Image resizing to 224 × 224 pixels.
- Training-time augmentation using horizontal flips, rotations and zooming.
- Separate training, validation and test datasets.
- SHA-256-based exact duplicate checking across dataset splits.

The dataset is not included in the Git repository. Obtain it from the original dataset source and arrange it in the directory structure shown below.

## Model Architectures

### 1. MobileNetV2 — Transfer Learning

MobileNetV2 uses ImageNet pretrained weights as its feature extraction backbone.

Architecture:

1. MobileNetV2 pretrained backbone with frozen layers.
2. Global Average Pooling.
3. Dropout regularization.
4. Sigmoid output layer for binary classification.

Additional configuration:

- Input size: 224 × 224 × 3
- Optimizer: Adam
- Loss: Binary Crossentropy
- Learning rate: 0.001
- Maximum epochs: 10
- Early stopping and model checkpointing.

Pixel values are rescaled to the range [-1, 1], as expected by MobileNetV2.

### 2. Custom CNN — Trained from Scratch

The custom model uses three convolutional blocks to learn image features.

Architecture:

1. Conv2D — 32 filters
2. MaxPooling2D
3. Conv2D — 64 filters
4. MaxPooling2D
5. Conv2D — 128 filters
6. MaxPooling2D
7. Global Average Pooling
8. Dropout and Dense classification layers
9. Sigmoid output layer

Additional configuration:

- Input size: 224 × 224 × 3
- Optimizer: Adam
- Loss: Binary Crossentropy
- Learning rate: 0.001
- Maximum epochs: 15
- Early stopping and model checkpointing.

Pixel values are rescaled to the range [0, 1].

## Streamlit Application

The project includes an interactive application for image-level Bird vs Drone classification.

### Application Features

- Upload JPG, JPEG and PNG images.
- Preview uploaded images.
- Select MobileNetV2 or Custom CNN.
- Compare predictions from both models.
- View predicted classes and model output scores.
- View the test performance of both models.

The application uses the saved best model checkpoints.

**Note:** The displayed model output scores are probabilities produced by the models. They are not calibrated confidence estimates.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | Pillow, NumPy |
| Data Analysis | Matplotlib, scikit-learn |
| Application | Streamlit |
| Models | Custom CNN, MobileNetV2 |
| Version Control | Git, GitHub |

## Project Structure

```text
aerial-object-classification-detection/
│
├── app/
│   └── app.py
│
├── datasets/
│   └── classification/
│       ├── train/
│       │   ├── bird/
│       │   └── drone/
│       ├── valid/
│       │   ├── bird/
│       │   └── drone/
│       └── test/
│           ├── bird/
│           └── drone/
│
├── models/
│   ├── custom_cnn_best.keras
│   ├── custom_cnn_final.keras
│   ├── mobilenetv2_best.keras
│   └── mobilenetv2_final.keras
│
├── notebooks/
│
├── outputs/
│   ├── classification_samples.png
│   ├── custom_cnn_confusion_matrix.png
│   ├── custom_cnn_training_history.png
│   ├── mobilenetv2_confusion_matrix.png
│   └── mobilenetv2_training_history.png
│
├── src/
│   ├── check_duplicates.py
│   ├── dataset_inspection.py
│   ├── data_pipeline.py
│   ├── explore_dataset.py
│   ├── train_custom_cnn.py
│   ├── train_mobilenet.py
│   ├── evaluate_custom_cnn.py
│   └── evaluate_mobilenet.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/aerial-object-classification-detection.git
cd aerial-object-classification-detection
```

Replace `YOUR_USERNAME` with the actual GitHub username.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the dataset

Place the classification images in the `datasets/classification/` directory using the folder structure shown above.

### 5. Prepare model files

Ensure the following trained model files are available in the `models/` directory:

- `mobilenetv2_best.keras`
- `custom_cnn_best.keras`

The application loads these best checkpoints by default.

### 6. Run the Streamlit application

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal.

## Training and Evaluation

Run the training scripts from the project root:

```bash
python src/train_custom_cnn.py
```

```bash
python src/train_mobilenet.py
```

Evaluate the trained models:

```bash
python src/evaluate_custom_cnn.py
```

```bash
python src/evaluate_mobilenet.py
```

The evaluation scripts generate classification reports, confusion matrices, test accuracy and test loss.

## Limitations

- The current implementation performs binary image classification, not object detection.
- It does not identify object locations or generate bounding boxes.
- The dataset contains a limited number of images compared with the diversity of real-world aerial imagery.
- Some source images may contain irrelevant content or questionable labels.
- Model performance may vary with changes in image quality, lighting, viewpoint and background.
- Test accuracy should not be interpreted as guaranteed real-world accuracy.

## Future Improvements

- Implement YOLOv8-based object detection.
- Generate bounding boxes around detected birds and drones.
- Expand and improve the dataset.
- Evaluate performance on additional real-world images.
- Explore fine-tuning pretrained models.
- Improve model deployment and inference performance.

## Learning Outcomes

- Deep Learning fundamentals.
- Convolutional Neural Networks.
- Transfer Learning using MobileNetV2.
- Image preprocessing and augmentation.
- Binary image classification.
- Model training and evaluation.
- Confusion matrix and classification metrics.
- Building interactive ML applications using Streamlit.

## Project Note

This project was developed as an academic and portfolio project to explore deep learning and computer vision techniques for aerial image classification.

**YOLOv8 object detection is currently future scope and is not part of the implemented classification application.**
