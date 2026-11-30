"""Split a folder-based image dataset into train/validation/test folders."""
import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Folder containing one subfolder per class")
    parser.add_argument("--output", default="./data", help="Output folder")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        raise ValueError("Train and validation fractions must be positive and sum to less than 1.")

    source = Path(args.source)
    output = Path(args.output)
    if not source.exists():
        raise FileNotFoundError(f"Source folder not found: {source}")

    # Find class folders directly under source, ignoring case.
    class_dirs = {p.name.lower(): p for p in source.iterdir() if p.is_dir()}
    missing = [c for c in EXPECTED if c not in class_dirs]
    if missing:
        raise ValueError(
            f"Could not find these class folders: {missing}\n"
            f"Folders found: {list(class_dirs)}\n"
            "Set --source to the directory that directly contains the six class folders."
        )

    random.seed(args.seed)
    total = 0
    for split in ["train", "val", "test"]:
        for cls in EXPECTED:
            (output / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in EXPECTED:
        images = [p for p in class_dirs[cls].rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        random.shuffle(images)
        n = len(images)
        if n < 3:
            raise ValueError(f"Class '{cls}' has only {n} images; at least 3 are needed.")
        n_train = int(n * args.train)
        n_val = int(n * args.val)
        # Ensure every split receives at least one image.
        n_train = max(1, n_train)
        n_val = max(1, n_val)
        if n_train + n_val >= n:
            n_train, n_val = n - 2, 1
        groups = {
            "train": images[:n_train],
            "val": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:]
        }
        for split, paths in groups.items():
            for i, path in enumerate(paths):
                # Prefix avoids collisions if source has repeated filenames.
                target = output / split / cls / f"{i:06d}_{path.name}"
                shutil.copy2(path, target)
                total += 1
        print(f"{cls:10s}: train={len(groups['train'])}, val={len(groups['val'])}, test={len(groups['test'])}")

    print(f"\nFinished. Copied {total} images to: {output.resolve()}")
    print("Splits: 70% train, 15% validation, 15% test (approximately).")

if __name__ == "__main__":
    main()
