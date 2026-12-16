from pathlib import Path
from collections import Counter
from PIL import Image
import json

ROOT = Path("/gscratch/fsarwar/CVGL")
DATA = ROOT / "datasets/CVCities"
OUTPUT = ROOT / "results/vlm"

OUTPUT.mkdir(parents=True, exist_ok=True)

CITIES = ["sydney", "singapore", "captown"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".webp", ".tif", ".tiff"
}

METADATA_EXTENSIONS = {
    ".csv", ".txt", ".json", ".mat",
    ".npy", ".npz", ".geojson", ".pkl",
    ".xlsx", ".xml"
}

summary = {}

for city in CITIES:

    city_path = DATA / city

    if not city_path.exists():
        print(f"[MISSING] {city_path}")
        continue

    print("\n" + "=" * 65)
    print("CITY:", city.upper())
    print("=" * 65)

    files = sorted(
        p for p in city_path.rglob("*")
        if p.is_file()
        and "__MACOSX" not in p.parts
        and not p.name.startswith(".")
    )

    images = [
        p for p in files
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    metadata = [
        p for p in files
        if p.suffix.lower() in METADATA_EXTENSIONS
    ]

    extensions = Counter(
        p.suffix.lower() for p in files
    )

    directories = Counter(
        str(p.parent.relative_to(city_path))
        for p in images
    )

    print("Total files:", len(files))
    print("Total images:", len(images))
    print("Metadata files:", len(metadata))

    print("\nFile extensions:")

    for ext, count in extensions.most_common():
        print(f"  {ext}: {count}")

    print("\nImage directories:")

    for directory, count in directories.most_common(20):
        print(f"  {directory}: {count}")

    print("\nSample images:")

    # Inspect examples from different directories
    # rather than only the first image folder.
    sampled_dirs = set()
    sample_info = []

    for path in images:

        directory = path.parent

        if directory in sampled_dirs:
            continue

        sampled_dirs.add(directory)

        try:
            with Image.open(path) as img:
                info = {
                    "path": str(path),
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode
                }

            sample_info.append(info)

            print(
                path.relative_to(city_path),
                f"| {info['width']} x {info['height']}"
            )

        except Exception as e:
            print("Image error:", path, str(e))

        if len(sample_info) >= 10:
            break

    print("\nMetadata files:")

    for path in metadata[:20]:

        print("\nFile:", path.relative_to(city_path))
        print("Size:", path.stat().st_size, "bytes")

        if path.suffix.lower() in {
            ".csv", ".txt", ".json", ".geojson"
        }:
            try:
                with open(
                    path,
                    encoding="utf-8",
                    errors="replace"
                ) as f:
                    print(f.read(800))

            except Exception as e:
                print("Read error:", str(e))

    summary[city] = {
        "total_files": len(files),
        "total_images": len(images),
        "metadata_files": len(metadata),
        "file_extensions": dict(extensions),
        "image_directories": dict(directories),
        "sample_images": sample_info,
        "metadata_paths": [
            str(p) for p in metadata
        ]
    }

print("\n" + "=" * 65)
print("OVERALL DATASET SUMMARY")
print("=" * 65)

total_images = 0

for city, info in summary.items():

    count = info["total_images"]
    total_images += count

    print(f"{city}: {count:,} images")

print(f"Combined images: {total_images:,}")

output_path = OUTPUT / "dataset_inspection.json"

with open(output_path, "w") as f:
    json.dump(summary, f, indent=2)

print("\nResults saved to:", output_path)

