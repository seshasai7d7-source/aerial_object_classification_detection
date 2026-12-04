
from pathlib import Path
from PIL import Image, UnidentifiedImageError

DATASET_PATH = Path("datasets/classification")

splits = ["train", "valid", "test"]
classes = ["bird", "drone"]

print("DATASET IMAGE INSPECTION")
print("-" * 45)

total_images = 0
corrupted_images = []

for split in splits:
    for category in classes:

        folder = DATASET_PATH / split / category

        if not folder.exists():
            print(f"Missing folder: {folder}")
            continue

        images = list(folder.glob("*"))

        valid_count = 0

        for image_path in images:
            if not image_path.is_file():
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()
                valid_count += 1

            except (UnidentifiedImageError, OSError):
                corrupted_images.append(str(image_path))

        total_images += valid_count

        print(f"{split}/{category}: {valid_count}")

print("-" * 45)
print("Total valid images:", total_images)
print("Corrupted images:", len(corrupted_images))

if corrupted_images:
    print("\nCorrupted files:")
    for image in corrupted_images:
        print(image)
