
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_pipeline import test_dataset, class_names

# Paths
MODEL_PATH = Path("models/custom_cnn_best.keras")
OUTPUT_PATH = Path("outputs")
OUTPUT_PATH.mkdir(exist_ok=True)

# Load best model
print("\nLoading best Custom CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate
print("\nEvaluating Custom CNN on test dataset...")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print("\nCUSTOM CNN TEST RESULTS")
print("-" * 40)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Predictions
probabilities = model.predict(test_dataset, verbose=1)

predicted_labels = (
    probabilities.flatten() >= 0.5
).astype(int)

actual_labels = np.concatenate([
    labels.numpy().flatten()
    for _, labels in test_dataset
]).astype(int)

# Classification report
print("\nCLASSIFICATION REPORT")
print("-" * 50)

print(
    classification_report(
        actual_labels,
        predicted_labels,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(actual_labels, predicted_labels)

print("\nCONFUSION MATRIX")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("Custom CNN - Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "custom_cnn_confusion_matrix.png"
)

plt.show()

print("\nCustom CNN evaluation completed!")
