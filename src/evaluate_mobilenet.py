
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Import class_names directly from data_pipeline
from data_pipeline import test_dataset, class_names

# Paths
MODEL_PATH = Path("models/mobilenetv2_best.keras")
OUTPUT_PATH = Path("outputs")
OUTPUT_PATH.mkdir(exist_ok=True)

# Load best model
print("\nLoading best MobileNetV2 model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate test dataset
print("\nEvaluating on test dataset...")
test_loss, test_accuracy = model.evaluate(test_dataset, verbose=1)

print("\nTEST RESULTS")
print("-" * 40)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Generate predictions
predicted_probabilities = model.predict(test_dataset, verbose=1)

predicted_labels = (
    predicted_probabilities.flatten() >= 0.5
).astype(int)

# Get actual labels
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

# Plot confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("MobileNetV2 - Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "mobilenetv2_confusion_matrix.png"
)

plt.show()

print("\nEvaluation completed!")
print("Confusion matrix saved to:")
print(OUTPUT_PATH / "mobilenetv2_confusion_matrix.png")
