import os
import random
import shutil

# ================== SETTINGS ==================
random.seed(42)
dataset_path = r"C:\Users\srinivas\Desktop\dataset"
output_path = r"C:\Users\srinivas\Desktop\dataset_split"

train_ratio = 0.7
val_ratio = 0.15

# ================== CREATE FOLDERS ==================
train_path = os.path.join(output_path, "train")
val_path = os.path.join(output_path, "val")
test_path = os.path.join(output_path, "test")

for path in [train_path, val_path, test_path]:
    os.makedirs(path, exist_ok=True)

# ================== SPLIT DATASET ==================
print(" Splitting dataset...\n")

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)

    if not os.path.isdir(class_path):
        continue

    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)

    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    os.makedirs(os.path.join(train_path, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_path, class_name), exist_ok=True)
    os.makedirs(os.path.join(test_path, class_name), exist_ok=True)

    for img in train_imgs:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(train_path, class_name, img))

    for img in val_imgs:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(val_path, class_name, img))

    for img in test_imgs:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(test_path, class_name, img))

    print(f" {class_name} → Train:{len(train_imgs)} Val:{len(val_imgs)} Test:{len(test_imgs)}")

print("\n Dataset split completed!")

# ================== COUNT IMAGES ==================
print("\n Verifying dataset...\n")

base_path = output_path
class_counts = {}

for split in ["train", "val", "test"]:
    print(f"\n {split.upper()}")

    split_path = os.path.join(base_path, split)

    for class_name in os.listdir(split_path):
        class_path = os.path.join(split_path, class_name)

        if os.path.isdir(class_path):
            count = len(os.listdir(class_path))
            print(f"{class_name} → {count}")

            if class_name not in class_counts:
                class_counts[class_name] = 0

            class_counts[class_name] += count

print("\n TOTAL IMAGES PER CLASS")
for cls, cnt in class_counts.items():
    print(f"{cls} → {cnt}")

print("\n All done successfully!")