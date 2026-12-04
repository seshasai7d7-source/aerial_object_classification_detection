
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random
from collections import Counter

# Dataset configuration
DATASET_PATH = Path("datasets/classification")
OUTPUT_PATH = Path("outputs")
OUTPUT_PATH.mkdir(exist_ok=True)

CLASSES = ["bird", "drone"]
SPLITS = ["train", "valid", "test"]

# 1. Display sample images
fig, axes = plt.subplots(4, 4, figsize=(12, 12))

for row, category in enumerate(CLASSES):
    folder = DATASET_PATH / "train" / category

    images = list(folder.glob("*.jpg"))
    samples = random.sample(images, min(8, len(images)))

    for col, image_path in enumerate(samples[:4]):
        img = Image.open(image_path).convert("RGB")

        ax = axes[row * 2, col]
        ax.imshow(img)
        ax.set_title(f"{category}: {image_path.name}")
        ax.axis("off")

    for col, image_path in enumerate(samples[4:8]):
        img = Image.open(image_path).convert("RGB")

        ax = axes[row * 2 + 1, col]
        ax.imshow(img)
        ax.set_title(category)
        ax.axis("off")

plt.suptitle("Bird vs Drone - Training Dataset Samples")
plt.tight_layout()

plt.savefig(OUTPUT_PATH / "classification_samples.png")
plt.show()

# 2. Analyze image dimensions
dimensions = []
dimension_counts = Counter()

for split in SPLITS:
    for category in CLASSES:

        folder = DATASET_PATH / split / category

        for image_path in folder.glob("*"):
            if not image_path.is_file():
                continue

            try:
                with Image.open(image_path) as img:
                    dimensions.append(img.size)
                    dimension_counts[img.size] += 1

            except Exception as error:
                print(f"Could not inspect {image_path}: {error}")

# 3. Display dimension statistics
widths = [width for width, height in dimensions]
heights = [height for width, height in dimensions]

print("\nIMAGE DIMENSION ANALYSIS")
print("-" * 45)
print("Total images:", len(dimensions))
print("Unique dimensions:", len(dimension_counts))
print("Most common dimensions:")

for size, count in dimension_counts.most_common(10):
    print(f"{size[0]} x {size[1]}: {count} images")

print("\nWidth range:", min(widths), "-", max(widths))
print("Height range:", min(heights), "-", max(heights))

print("\nVisualization saved to:")
print(OUTPUT_PATH / "classification_samples.png")
