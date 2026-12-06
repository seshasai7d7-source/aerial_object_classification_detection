# Aerial Object Classification & Detection

A deep learning project that classifies aerial images into **Bird** or **Drone** categories using TensorFlow/Keras. The project compares a Custom Convolutional Neural Network (CNN) with MobileNetV2 transfer learning and provides an interactive Streamlit application for image classification.

<p align="center">
  <img src="screenshots/app-home.png" alt="Aerial Object Classification application" width="850">
</p>

## Project Overview

The goal of this project is to explore deep learning techniques for distinguishing birds from drones in aerial images.

Two image classification models are implemented and evaluated:

- **Custom CNN:** A convolutional neural network built and trained from scratch.
- **MobileNetV2:** A pretrained model using transfer learning with a frozen feature extraction backbone.

A Streamlit application allows users to upload images, select a model, and compare predictions from both models.

**Project scope:** This implementation performs image-level classification. It does not currently perform object localization, bounding-box detection, or real-time video detection. YOLOv8-based object detection is a possible future extension.

## Model Performance

Both models were evaluated using the same test dataset containing 214 images.

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| MobileNetV2 | **97.66%** | 0.0583 |
| Custom CNN | 78.50% | 0.4751 |

### Performance Comparison

MobileNetV2 achieved higher test accuracy than the Custom CNN on this dataset. This demonstrates the benefit of transfer learning for this particular image classification task.

<p align="center">
  <img src="outputs/mobilenetv2_confusion_matrix.png" alt="MobileNetV2 confusion matrix" width="420">
  <img src="outputs/custom_cnn_confusion_matrix.png" alt="Custom CNN confusion matrix" width="420">
</p>

## Application Screenshots

### Application Homepage

<p align="center">
  <img src="screenshots/app-home.png" alt="Application homepage" width="850">
</p>

### Bird Classification

<p align="center">
  <img src="screenshots/bird-prediction.png" alt="Bird classification results" width="850">
</p>

### Drone Classification

<p align="center">
  <img src="screenshots/drone-prediction.png" alt="Drone classification results" width="850">
</p>

### Model Performance

<p align="center">
  <img src="screenshots/model-performance.png" alt="Model performance comparison" width="850">
</p>

## Dataset

The project uses a dataset containing aerial images belonging to two classes:

- Bird
- Drone

**Dataset source:** [Google Drive – Aerial Object Classification Dataset](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh)

### Dataset Distribution

| Dataset Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 120 | 94 | 214 |
| **Total** | **1,751** | **1,567** | **3,318** |

The original dataset specification indicated 215 test images. However, the downloaded dataset contained 214 test images. The project uses the actual available images without duplicating or artificially adding samples.

### Dataset Preprocessing

- Images are loaded in RGB format.
- Images are resized to 224 × 224 pixels.
- Binary labels are used for Bird and Drone classification.
- Training images undergo data augmentation.
- Training, validation, and testing datasets are handled separately.
- A SHA-256-based script is included for checking exact duplicate image files.

The dataset itself is not included in this GitHub repository.

## Deep Learning Models

### 1. Custom CNN

A convolutional neural network developed from scratch.

Architecture components:

- Convolutional layers
- ReLU activation
- Max pooling
- Global average pooling
- Dropout regularization
- Fully connected layers
- Sigmoid output for binary classification

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Binary Crossentropy
- Epochs: 15
- Early stopping based on validation loss
- Model checkpointing

Training history:

<p align="center">
  <img src="outputs/custom_cnn_training_history.png" alt="Custom CNN training history" width="750">
</p>

### 2. MobileNetV2 Transfer Learning

MobileNetV2 pretrained on ImageNet is used as the feature extraction backbone.

Implementation details:

- Pretrained MobileNetV2 with ImageNet weights
- Frozen pretrained backbone
- Image augmentation
- MobileNetV2 input preprocessing
- Global average pooling
- Dropout regularization
- Dense sigmoid classification output

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Binary Crossentropy
- Epochs: 10
- Early stopping based on validation loss
- Best model checkpointing

Training history:

<p align="center">
  <img src="outputs/mobilenetv2_training_history.png" alt="MobileNetV2 training history" width="750">
</p>

## Streamlit Application

The project includes an interactive web application built with Streamlit.

Features:

- Upload Bird or Drone images.
- Preview uploaded images.
- Select Custom CNN or MobileNetV2.
- Compare predictions from both models.
- Display predicted class and class scores.
- View model performance information.
- Clear uploaded images and try another prediction.

The displayed class scores are model outputs, not calibrated probabilities of real-world correctness.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | Image preprocessing, augmentation |
| Models | Custom CNN, MobileNetV2 |
| Data Processing | NumPy, Pillow |
| Visualization | Matplotlib |
| Evaluation | Scikit-learn |
| User Interface | Streamlit |
| Version Control | Git, GitHub |

## Project Structure

```text
aerial_object_classification_detection/
│
├── app/
│   └── app.py
│
├── datasets/                  # Download separately; not committed
│   └── classification/
│       ├── train/
│       ├── valid/
│       └── test/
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

The `models/` directory contains the best model checkpoints used by the application. Final training checkpoints are excluded from version control. The dataset and Python virtual environment are also excluded.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/seshasai7d7-source/aerial_object_classification_detection.git
cd aerial_object_classification_detection
```

### 2. Create a Virtual Environment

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

### 4. Download and Prepare the Dataset

Download the dataset from the [Google Drive dataset link](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh).

Place the extracted classification dataset in this structure:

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

Ensure the two best model files are present in the `models/` directory.

```powershell
streamlit run app/app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

**Note:** The Streamlit application requires the trained model files. The dataset is needed for running the training and evaluation scripts, but not for making predictions with the saved models.

## Training the Models

To train the Custom CNN:

```powershell
python src/train_custom_cnn.py
```

To train MobileNetV2:

```powershell
python src/train_mobilenet.py
```

The training scripts save the best checkpoints and final training models under `models/`, and training history plots under `outputs/`.

## Model Evaluation

Evaluate the Custom CNN:

```powershell
python src/evaluate_custom_cnn.py
```

Evaluate MobileNetV2:

```powershell
python src/evaluate_mobilenet.py
```

Evaluation scripts report test loss, accuracy, classification metrics, and confusion matrices.

## Limitations

- The current implementation supports only two classes: Bird and Drone.
- Classification is performed on the entire uploaded image.
- The system does not identify object locations or generate bounding boxes.
- Performance depends on the quality and distribution of the training dataset.
- Results on unseen images may differ from the reported test performance.
- Model scores should not be interpreted as calibrated confidence estimates.
- Real-time video processing and deployment to aerial monitoring systems are outside the current scope.

## Future Improvements

- Implement YOLOv8-based object detection.
- Add bounding-box localization.
- Extend classification to additional aerial object categories.
- Explore fine-tuning pretrained models.
- Improve robustness across different lighting, backgrounds, and image conditions.
- Explore real-time camera or video-stream classification.

## Skills and Learning Outcomes

- Deep Learning
- Computer Vision
- Image Classification
- Convolutional Neural Networks
- Transfer Learning
- TensorFlow and Keras
- MobileNetV2
- Data Preprocessing and Augmentation
- Model Evaluation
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

**Note:** This is an educational and portfolio project demonstrating image classification using deep learning techniques.
