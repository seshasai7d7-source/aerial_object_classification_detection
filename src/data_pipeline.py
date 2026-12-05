
from pathlib import Path
import tensorflow as tf

# Configuration
DATASET_PATH = Path("datasets/classification")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

# Load datasets
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=True,
    seed=SEED
)

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "valid",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=False
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=False
)

# Verify class mappings
class_names = train_dataset.class_names

if valid_dataset.class_names != class_names:
    raise ValueError("Validation class mapping does not match training.")

if test_dataset.class_names != class_names:
    raise ValueError("Test class mapping does not match training.")

print("\nCLASS MAPPING")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")

# Optimize dataset loading
train_dataset = train_dataset.prefetch(AUTOTUNE)
valid_dataset = valid_dataset.prefetch(AUTOTUNE)
test_dataset = test_dataset.prefetch(AUTOTUNE)

# Inspect one batch
images, labels = next(iter(train_dataset))

print("\nDATA PIPELINE VERIFICATION")
print("-" * 40)
print("Training image batch shape:", images.shape)
print("Training label batch shape:", labels.shape)
print("Image data type:", images.dtype)
print("Pixel value range:",
      float(tf.reduce_min(images)),
      "to",
      float(tf.reduce_max(images)))

print("\nDATASET BATCH COUNTS")
print("Training batches:", len(train_dataset))
print("Validation batches:", len(valid_dataset))
print("Testing batches:", len(test_dataset))

print("\nData pipeline created successfully!")
