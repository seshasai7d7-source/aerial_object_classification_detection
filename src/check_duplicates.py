
from pathlib import Path
from collections import defaultdict
import hashlib

DATASET_PATH = Path("datasets/classification")
SPLITS = ["train", "valid", "test"]

hash_locations = defaultdict(list)

for split in SPLITS:
    split_path = DATASET_PATH / split

    for image_path in split_path.rglob("*"):
        if not image_path.is_file():
            continue

        try:
            with open(image_path, "rb") as image_file:
                file_hash = hashlib.sha256(
                    image_file.read()
                ).hexdigest()

            hash_locations[file_hash].append(
                (split, image_path)
            )

        except Exception as error:
            print(f"Could not read {image_path}: {error}")

duplicate_groups = {
    file_hash: locations
    for file_hash, locations in hash_locations.items()
    if len(locations) > 1
}

cross_split_groups = {
    file_hash: locations
    for file_hash, locations in duplicate_groups.items()
    if len(set(split for split, _ in locations)) > 1
}

print("\nDATASET DUPLICATE AUDIT")
print("-" * 45)
print("Unique image hashes:", len(hash_locations))
print("Duplicate groups:", len(duplicate_groups))
print("Duplicates across splits:", len(cross_split_groups))

if cross_split_groups:
    print("\nCROSS-SPLIT DUPLICATES")

    for locations in cross_split_groups.values():
        for split, path in locations:
            print(f"{split}: {path}")
        print("-" * 30)
else:
    print("\nNo exact duplicates found across dataset splits.")

print("\nDuplicate audit completed.")
