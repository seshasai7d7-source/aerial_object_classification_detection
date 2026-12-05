
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from data_pipeline import train_dataset, valid_dataset

# Configuration
IMAGE_SIZE = (224, 224)
MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")

MODEL_PATH.mkdir(exist_ok=True)
OUTPUT_PATH.mkdir(exist_ok=True)

EPOCHS = 10

# 1. Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
], name="data_augmentation")

# 2. Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# 3. Build classification model
inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))

x = data_augmentation(inputs)

# MobileNetV2 expects pixel values in [-1, 1]
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# 4. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 5. Display model architecture
model.summary()

# 6. Training callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH / "mobilenetv2_best.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]

# 7. Train model
print("\nStarting MobileNetV2 training...")

history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 8. Save final model
model.save(MODEL_PATH / "mobilenetv2_final.keras")

# 9. Plot training history
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("MobileNetV2 Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("MobileNetV2 Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig(OUTPUT_PATH / "mobilenetv2_training_history.png")
plt.show()

print("\nTraining completed!")
print("Best model:", MODEL_PATH / "mobilenetv2_best.keras")
print("Final model:", MODEL_PATH / "mobilenetv2_final.keras")
