import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path("/gscratch/fsarwar/CVGL")
DATA = ROOT / "datasets/CVCities"
OUTPUT = ROOT / "results/vlm/manifests"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
RNG = np.random.default_rng(SEED)

CITIES = {
    "sydney": 3940,
    "singapore": 5564,
    "captown": 10586
}

# Initial experimental targets.
# Actual counts depend on geographic separation.
TARGETS = {
    "train": 2000,
    "validation": 300,
    "sydney_test": 500,
    "singapore_test": 500,
    "captown_test": 500
}

EARTH_RADIUS = 6371000.0
BUFFER_METERS = 250
MIN_NEGATIVE_DISTANCE = 500
DISTANT_THRESHOLD = 2500


def save_jsonl(path, rows):

    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_city(city):

    city_root = DATA / city
    metadata = city_root / city / "img_info.csv"

    assert metadata.is_file(), metadata

    rows = []
    seen = set()

    with open(metadata, newline="") as f:

        reader = csv.reader(f)

        for line_number, row in enumerate(reader, 1):

            if not row:
                continue

            assert len(row) == 6, (
                city, line_number, row
            )

            image_id, lon, lat, name, sat, ground = row

            assert name == city
            assert image_id not in seen

            lon = float(lon)
            lat = float(lat)

            assert -180 <= lon <= 180
            assert -90 <= lat <= 90

            sat_path = city_root / sat
            ground_path = city_root / ground

            assert sat_path.is_file(), sat_path
            assert ground_path.is_file(), ground_path

            assert sat_path.stem == image_id
            assert ground_path.stem == image_id

            seen.add(image_id)

            rows.append({
                "id": f"{city}:{image_id}",
                "city": city,
                "longitude": lon,
                "latitude": lat,
                "ground": str(ground_path),
                "satellite": str(sat_path)
            })

    assert len(rows) == CITIES[city], (
        city, len(rows), CITIES[city]
    )

    print(f"[OK] {city}: {len(rows)} validated pairs")

    return rows


def geographic_distance(query, candidates):

    lat1 = np.radians(query["latitude"])
    lon1 = np.radians(query["longitude"])

    lat2 = np.radians([
        r["latitude"] for r in candidates
    ])

    lon2 = np.radians([
        r["longitude"] for r in candidates
    ])

    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    return (
        2 * EARTH_RADIUS
        * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    )


def project_coordinates(rows):

    # Local metric approximation for spatial splitting.

    lat = np.radians([
        r["latitude"] for r in rows
    ])

    lon = np.radians([
        r["longitude"] for r in rows
    ])

    x = (
        EARTH_RADIUS
        * (lon - lon.mean())
        * np.cos(lat.mean())
    )

    y = EARTH_RADIUS * (lat - lat.mean())

    return np.column_stack([x, y])


def split_sydney(rows):

    xy = project_coordinates(rows)

    # Split along the geographic axis
    # with the largest spatial extent.

    axis = int(np.argmax(np.ptp(xy, axis=0)))

    values = xy[:, axis]

    boundary1, boundary2 = np.quantile(
        values, [0.70, 0.85]
    )

    partitions = {
        "train": [],
        "validation": [],
        "sydney_test": [],
        "buffer_excluded": []
    }

    for row, position in zip(rows, values):

        if position < boundary1 - BUFFER_METERS:

            key = "train"

        elif (
            boundary1 + BUFFER_METERS
            <= position
            < boundary2 - BUFFER_METERS
        ):

            key = "validation"

        elif position >= boundary2 + BUFFER_METERS:

            key = "sydney_test"

        else:

            key = "buffer_excluded"

        partitions[key].append(row)

    print("\nSpatial split axis:", ["east-west", "north-south"][axis])

    # Audit minimum separation using 3D
    # Earth-centered coordinates.

    def xyz(records):

        lat = np.radians([
            r["latitude"] for r in records
        ])

        lon = np.radians([
            r["longitude"] for r in records
        ])

        return EARTH_RADIUS * np.column_stack([
            np.cos(lat) * np.cos(lon),
            np.cos(lat) * np.sin(lon),
            np.sin(lat)
        ])

    names = ["train", "validation", "sydney_test"]

    for i, name1 in enumerate(names):

        for name2 in names[i + 1:]:

            a = partitions[name1]
            b = partitions[name2]

            assert a and b, (
                "Empty partition", name1, name2
            )

            tree = cKDTree(xyz(a))

            distances, _ = tree.query(xyz(b), k=1)

            chord = distances.min()

            minimum = (
                2 * EARTH_RADIUS
                * np.arcsin(
                    np.clip(
                        chord / (2 * EARTH_RADIUS),
                        0, 1
                    )
                )
            )

            print(
                f"{name1} vs {name2}: "
                f"minimum distance {minimum:.1f} m"
            )

    return partitions


def construct_examples(records, split, target):

    if len(records) < 2:
        raise ValueError(f"Insufficient records: {split}")

    shuffled = RNG.permutation(len(records))

    selected = []

    for i in shuffled:

        query = records[int(i)]

        distances = geographic_distance(
            query, records
        )

        nearby = np.flatnonzero(
            (distances >= MIN_NEGATIVE_DISTANCE)
            & (distances < DISTANT_THRESHOLD)
        )

        distant = np.flatnonzero(
            distances >= DISTANT_THRESHOLD
        )

        # Randomize negative sampling policy.
        prefer_nearby = bool(RNG.integers(0, 2))

        if prefer_nearby and len(nearby):

            pool = nearby
            negative_type = "nearby"

        elif len(distant):

            pool = distant
            negative_type = "distant"

        elif len(nearby):

            pool = nearby
            negative_type = "nearby"

        else:
            continue

        j = int(RNG.choice(pool))

        negative = records[j]

        selected.append({
            "query": query,
            "negative": negative,
            "negative_type": negative_type,
            "negative_distance_m": float(distances[j])
        })

        if len(selected) >= target:
            break

    # Balance A/B labels independently
    # from geographic difficulty.

    labels = np.array([
        "A" if i % 2 == 0 else "B"
        for i in range(len(selected))
    ])

    RNG.shuffle(labels)

    examples = []

    for i, (item, label) in enumerate(
        zip(selected, labels)
    ):

        query = item["query"]
        negative = item["negative"]

        positive_path = query["satellite"]
        negative_path = negative["satellite"]

        if label == "A":
            candidate_a = positive_path
            candidate_b = negative_path

        else:
            candidate_a = negative_path
            candidate_b = positive_path

        examples.append({
            "example_id": f"{split}_{i:05d}",
            "split": split,
            "city": query["city"],
            "query_id": query["id"],
            "negative_id": negative["id"],
            "ground": query["ground"],
            "candidate_a": candidate_a,
            "candidate_b": candidate_b,
            "label": str(label),
            "negative_type": item["negative_type"],
            "negative_distance_m": round(
                item["negative_distance_m"], 2
            )
        })

    return examples


# --------------------------------------------------
# 1. Validate all original correspondences
# --------------------------------------------------

all_cities = {
    city: load_city(city)
    for city in CITIES
}

save_jsonl(
    OUTPUT / "all_image_pairs.jsonl",
    [
        row
        for records in all_cities.values()
        for row in records
    ]
)

# --------------------------------------------------
# 2. Construct geographic partitions
# --------------------------------------------------

partitions = split_sydney(all_cities["sydney"])

partitions["singapore_test"] = all_cities["singapore"]
partitions["captown_test"] = all_cities["captown"]

print("\n=== AVAILABLE LOCATIONS ===")

for name, records in partitions.items():

    print(name, len(records))

    save_jsonl(
        OUTPUT / f"{name}_locations.jsonl",
        records
    )

# Verify that partitions do not share image IDs.

names = list(partitions)

for i, a in enumerate(names):

    ids_a = {r["id"] for r in partitions[a]}

    for b in names[i + 1:]:

        ids_b = {r["id"] for r in partitions[b]}

        assert ids_a.isdisjoint(ids_b)

print("[OK] No image IDs shared across partitions")

# --------------------------------------------------
# 3. Construct three-image examples
# --------------------------------------------------

summary = {
    "seed": SEED,
    "available_pairs": {
        city: len(records)
        for city, records in all_cities.items()
    },
    "buffer_m": BUFFER_METERS,
    "minimum_negative_distance_m": MIN_NEGATIVE_DISTANCE,
    "distant_threshold_m": DISTANT_THRESHOLD,
    "partitions": {}
}

for split, target in TARGETS.items():

    examples = construct_examples(
        partitions[split],
        split,
        target
    )

    assert examples, f"No examples generated: {split}"

    labels = Counter(
        r["label"] for r in examples
    )

    negative_types = Counter(
        r["negative_type"] for r in examples
    )

    save_jsonl(
        OUTPUT / f"{split}.jsonl",
        examples
    )

    summary["partitions"][split] = {
        "available_locations": len(partitions[split]),
        "requested_examples": target,
        "actual_examples": len(examples),
        "labels": dict(labels),
        "negative_types": dict(negative_types)
    }

    print("\n", split.upper())
    print("Examples:", len(examples))
    print("Labels:", dict(labels))
    print("Negatives:", dict(negative_types))

summary["buffer_excluded"] = len(
    partitions["buffer_excluded"]
)

summary["total_examples"] = sum(
    item["actual_examples"]
    for item in summary["partitions"].values()
)

with open(OUTPUT / "dataset_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL DATASET SUMMARY ===")
print(json.dumps(summary, indent=2))

print("\n[OK] Saved manifests to:", OUTPUT)

