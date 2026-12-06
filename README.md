# Aerial Object Classification & Detection

A deep learning project that distinguishes **Birds** from **Drones** in aerial images using TensorFlow and Keras. This project compares a Custom Convolutional Neural Network (CNN) with MobileNetV2 transfer learning and provides an interactive Streamlit application for image classification.

<p align="center">
  <img src="screenshots/app-home.png" alt="Aerial Object Classification application" width="850">
</p>

## Project Overview

Identifying birds and drones in aerial imagery is an interesting computer vision challenge. This project explores deep learning approaches for classifying aerial images into two categories:

- **Bird**
- **Drone**

Two models are implemented and evaluated:

| Model | Approach |
|---|---|
| Custom CNN | Convolutional neural network trained from scratch |
| MobileNetV2 | ImageNet-pretrained model used for transfer learning with a frozen feature extraction backbone |

An interactive Streamlit interface allows users to upload images, generate predictions, and compare the outputs of both models.

> **Current scope:** This project performs image-level classification. It does not currently implement bounding-box detection, object localization, or real-time video detection. YOLOv8-based object detection is planned as a possible future extension.

## Model Performance

Both models were evaluated on the same independent test split containing **214 images**.

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| MobileNetV2 | **97.66%** | 0.0583 |
| Custom CNN | 78.50% | 0.4751 |

### Confusion Matrices

<p align="center">
  <img src="outputs/mobilenetv2_confusion_matrix.png" alt="MobileNetV2 confusion matrix" width="420">
  <img src="outputs/custom_cnn_confusion_matrix.png" alt="Custom CNN confusion matrix" width="420">
</p>

MobileNetV2 achieved higher test accuracy than the Custom CNN on this dataset. This comparison demonstrates the potential benefit of transfer learning for this particular classification task.

## Application Screenshots

### Application Interface

<p align="center">
  <img src="screenshots/app-home.png" alt="Streamlit application homepage" width="850">
</p>

### Bird Classification

<p align="center">
  <img src="screenshots/bird-prediction.png" alt="Bird image classification result" width="850">
</p>

### Drone Classification

<p align="center">
  <img src="screenshots/drone-prediction.png" alt="Drone image classification result" width="850">
</p>

### Model Comparison

<p align="center">
  <img src="screenshots/model-performance.png" alt="Model performance comparison in Streamlit" width="850">
</p>

## Dataset

The project uses an aerial image dataset containing two classes: Bird and Drone.

**Dataset source:** [Aerial Object Classification Dataset – Google Drive](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh)

### Dataset Distribution

| Dataset Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 120 | 94 | 214 |
| **Total** | **1,751** | **1,567** | **3,318** |

**Dataset note:** The original dataset specification indicated 215 test images. However, the downloaded dataset contained 214 test images. All reported results use the actual available dataset without duplicating or artificially adding samples.

### Data Preprocessing

- Images loaded in RGB format.
- Images resized to 224 × 224 pixels.
- Binary labels for Bird and Drone classes.
- Data augmentation applied during training.
- Separate training, validation, and test datasets.
- SHA-256-based exact duplicate checking across dataset splits.

The dataset is not included in this repository and must be downloaded separately.

## Deep Learning Models

### 1. Custom CNN

A convolutional neural network designed and trained from scratch to classify aerial images.

**Architecture components:**

- Convolutional layers
- ReLU activation functions
- Max pooling
- Global average pooling
- Dropout regularization
- Fully connected layers
- Sigmoid output layer for binary classification

**Training configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Crossentropy |
| Maximum Epochs | 15 |
| Early Stopping | Based on validation loss |
| Checkpointing | Best model saved |

**Training history:**

<p align="center">
  <img src="outputs/custom_cnn_training_history.png" alt="Custom CNN training and validation history" width="750">
</p>

### 2. MobileNetV2 – Transfer Learning

MobileNetV2 pretrained on ImageNet is used as a feature extraction backbone.

The pretrained backbone is frozen, while a custom classification head is trained for the Bird and Drone classes.

**Implementation details:**

- ImageNet-pretrained MobileNetV2
- Frozen pretrained feature extraction layers
- Image augmentation
- MobileNetV2 input preprocessing
- Global average pooling
- Dropout regularization
- Dense sigmoid classification output

**Training configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Crossentropy |
| Maximum Epochs | 10 |
| Early Stopping | Based on validation loss |
| Checkpointing | Best model saved |

**Training history:**

<p align="center">
  <img src="outputs/mobilenetv2_training_history.png" alt="MobileNetV2 training and validation history" width="750">
</p>

## Streamlit Application

The project includes an interactive web interface developed using Streamlit.

**Features:**

- Upload Bird or Drone images.
- Preview the uploaded image.
- Select either Custom CNN or MobileNetV2.
- Compare predictions from both models.
- Display the predicted class and class scores.
- View model performance information.
- Clear the uploaded image and test another image.

The displayed class scores are model outputs and should not be interpreted as calibrated probabilities of real-world correctness.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | Image preprocessing, augmentation |
| Models | Custom CNN, MobileNetV2 |
| Data Processing | NumPy, Pillow |
| Visualization | Matplotlib |
| Model Evaluation | Scikit-learn |
| User Interface | Streamlit |
| Version Control | Git, GitHub |

## Repository Structure

```text
aerial_object_classification_detection/
│
├── app/
│   └── app.py
│
├── datasets/                       # Download separately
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
│   └── mobilenetv2_best.keras
│
├── outputs/
│   ├── classification_samples.png
│   ├── custom_cnn_confusion_matrix.png
│   ├── custom_cnn_training_history.png
│   ├── mobilenetv2_confusion_matrix.png
│   └── mobilenetv2_training_history.png
│
├── screenshots/
│   ├── app-home.png
│   ├── bird-prediction.png
│   ├── drone-prediction.png
│   └── model-performance.png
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

The repository includes the best trained model checkpoints used by the Streamlit application. Final training checkpoints, the original dataset, and the Python virtual environment are excluded from version control.

## Installation and Setup

### Prerequisites

- Python 3.11 recommended
- pip
- Git

### 1. Clone the Repository

```powershell
git clone https://github.com/seshasai7d7-source/aerial_object_classification_detection.git

cd aerial_object_classification_detection
```

### 2. Create and Activate a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv venv

.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Download the Dataset

Download the dataset from:

[Aerial Object Classification Dataset – Google Drive](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh)

Extract the classification dataset into the following structure:

```text
datasets/
└── classification/
    ├── train/
    │   ├── bird/
    │   └── drone/
    ├── valid/
    │   ├── bird/
    │   └── drone/
    └── test/
        ├── bird/
        └── drone/
```

### 5. Run the Streamlit Application

Ensure the following trained model files are available:

- `models/custom_cnn_best.keras`
- `models/mobilenetv2_best.keras`

Start the application:

```powershell
streamlit run app/app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

**Important:** The saved models are required to run the application. The dataset is required for training and evaluation, but not for predictions using the existing model files.

## Training

To train the Custom CNN:

```powershell
python src/train_custom_cnn.py
```

To train MobileNetV2:

```powershell
python src/train_mobilenet.py
```

The training scripts save the best checkpoints and final models under `models/`, along with training history plots under `outputs/`.

## Model Evaluation

Evaluate the Custom CNN:

```powershell
python src/evaluate_custom_cnn.py
```

Evaluate MobileNetV2:

```powershell
python src/evaluate_mobilenet.py
```

The evaluation scripts report:

- Test loss
- Test accuracy
- Classification metrics
- Confusion matrices

## Limitations

- Only two categories are currently supported: Bird and Drone.
- Classification is performed on the complete uploaded image.
- Object localization and bounding-box detection are not implemented.
- The model's performance depends on the quality and diversity of the dataset.
- Results on unseen images may differ from the reported test performance.
- Model scores are not calibrated confidence estimates.
- Real-time video processing and deployment to aerial monitoring systems are outside the current implementation.

## Future Improvements

- Implement YOLOv8-based object detection.
- Add bounding-box localization.
- Extend the system to recognize additional aerial object categories.
- Explore fine-tuning pretrained models.
- Improve robustness under different lighting and background conditions.
- Explore real-time camera and video-stream processing.

## Skills and Learning Outcomes

- Deep Learning
- Computer Vision
- Image Classification
- Convolutional Neural Networks
- Transfer Learning
- TensorFlow and Keras
- MobileNetV2
- Data Preprocessing and Augmentation
- Model Evaluation and Performance Analysis
- Confusion Matrix and Classification Metrics
- Python
- Streamlit Application Development
- Git and GitHub

## Author

**Kolla Sesha Sai**

- GitHub: [seshasai7d7-source](https://github.com/seshasai7d7-source)
- LinkedIn: [Kolla Sesha Sai](https://linkedin.com/in/sesha-sai-kolla)

---

If you find this project useful, feel free to explore the repository and share your feedback.

*This is an educational and portfolio project demonstrating deep learning-based image classification.*
