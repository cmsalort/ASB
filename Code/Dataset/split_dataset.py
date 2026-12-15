from pathlib import Path
from collections import Counter, defaultdict
from copy import deepcopy
import random
import shutil
import csv

# Path to the original dataset
dataset_path = Path("Dataset/images")

# Identify the class directories
classes = sorted([
    folder.name
    for folder in dataset_path.iterdir()
    if folder.is_dir()
])

frame_counts: Counter[str] = Counter()

# Group images by their original video
video_groups = defaultdict(list)

for class_dir in classes:
    for image_path in sorted((dataset_path / class_dir).rglob("*")):
        if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg"}:
            video_name = image_path.name.rsplit("_frame_", 1)[0]

            video_groups[video_name].append((image_path, class_dir))

            frame_counts[class_dir] += 1

# Display the classes
print("Classes found:")

for class_name in classes:
    print(f"{class_name}: {frame_counts[class_name]}")

print("\nTotal classes:", len(classes))
print("Total images:", sum(frame_counts.values()))

print("\nVideos found:")
for video_name, images in video_groups.items():
    print(f"{video_name}: {len(images)}")

print("\nTotal unique videos:", len(video_groups))
print("Total grouped images:", sum(len(images) for images in video_groups.values()))

# Verify that every image belongs to a video group
assert sum(frame_counts.values()) == sum(
    len(images) for images in video_groups.values()
), "Image count mismatch!"

# Count images per class and per video
video_class_counts: dict[str, Counter[str]] = defaultdict(Counter)

for video_name, images in video_groups.items():
    for image_path, class_dir in images:
        video_class_counts[video_name][class_dir] += 1

print("\nImages per class and video:")
for video_name, class_counts in video_class_counts.items():
    print(f"{video_name}:")
    for class_name, count in class_counts.items():
        print(f"  {class_name}: {count}")

# Desired dataset proportions
split_ratios = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

# Calculate the target number of images per class for each split
target_counts = defaultdict(dict)

for split_name, ratio in split_ratios.items():
    for class_name, total_count in frame_counts.items():
        target_counts[class_name][split_name] = total_count * ratio

print("\nTarget counts per class for each split:")
for split_name in split_ratios.keys():
    print(f"{split_name}:")
    for class_name in sorted(classes):
        print(f"  {class_name}: {target_counts[class_name][split_name]:.2f}")

# Calculate the normalized absolute error
def calculate_error(actual_counts, target_counts, frame_counts):

    error = 0.0

    for class_name, split_counts in target_counts.items():
        for split_name, target in split_counts.items():

            actual = actual_counts[class_name][split_name]

            if frame_counts[class_name] > 0:
                error += abs(actual - target) / frame_counts[class_name]

    return error

# Test the error function with no assigned images
actual_counts = defaultdict(Counter)

print("\nInitial error:", calculate_error(
    actual_counts,
    target_counts,
    frame_counts
))

print("Perfect distribution error:", calculate_error(
    target_counts,
    target_counts,
    frame_counts
))

# Set random seed for reproducibility
random.seed(42)

# Available dataset splits
splits = list(split_ratios.keys())

# Random initial assignment
video_assignments = {}

for video_name in sorted(video_groups.keys()):

    selected_split = random.choices(
        population=splits,
        weights=list(split_ratios.values()),
        k=1
    )[0]

    # Store the assignment
    video_assignments[video_name] = selected_split

# Calculate actual image counts
# Calculate actual image counts
actual_counts = defaultdict(Counter)

for video_name, split_name in video_assignments.items():

    for class_name, count in video_class_counts[video_name].items():
        actual_counts[class_name][split_name] += count

print("\nRandom assignment results:")

for split_name in splits:

    print(f"\n{split_name}:")

    for class_name in classes:
        actual = actual_counts[class_name][split_name]
        target = target_counts[class_name][split_name]

        print(f"  {class_name}: {actual} / {target:.2f}")

print("\nTotal assigned videos:", len(video_assignments))

print("Total assigned images:", sum(
    sum(counts.values())
    for counts in actual_counts.values()
))

initial_error = calculate_error(
    actual_counts,
    target_counts,
    frame_counts
)

print(f"Random assignment error: {initial_error:.6f}")

# Move a video from its current split to a new split
def move_video(
    video_name,
    new_split,
    video_assignments,
    video_class_counts,
    actual_counts
):

    old_split = video_assignments[video_name]

    # If the video is already in the desired split
    if old_split == new_split:
        return

    # Update the image counts
    for class_name, count in video_class_counts[video_name].items():
        actual_counts[class_name][old_split] -= count
        actual_counts[class_name][new_split] += count

    # Update the video assignment
    video_assignments[video_name] = new_split

    # Select a video for testing
test_video = sorted(video_assignments.keys())[0]

original_split = video_assignments[test_video]

# Select a different split
new_split = next(
    split for split in splits
    if split != original_split
)

# Perform one pass of local search
def local_search_pass(
    video_assignments,
    video_class_counts,
    actual_counts,
    target_counts,
    frame_counts,
    splits
):

    current_error = calculate_error(
        actual_counts,
        target_counts,
        frame_counts
    )

    accepted_moves = 0

    videos = sorted(video_assignments.keys())
    random.shuffle(videos)

    for video_name in videos:

        original_split = video_assignments[video_name]

        for new_split in splits:

            if new_split == original_split:
                continue

            # 1. Temporarily move the video
            move_video(
                video_name,
                new_split,
                video_assignments,
                video_class_counts,
                actual_counts
            )

            # 2. Calculate the new error
            new_error = calculate_error(
                actual_counts,
                target_counts,
                frame_counts
            )

            # 3. Accept or revert the movement
            if new_error < current_error - 1e-12:
                current_error = new_error
                accepted_moves += 1
                break
            else:
                # Revert the move
                move_video(
                    video_name,
                    original_split,
                    video_assignments,
                    video_class_counts,
                    actual_counts
                )

    return current_error, accepted_moves

# Perform local search until convergence
def local_search(
    video_assignments,
    video_class_counts,
    actual_counts,
    target_counts,
    frame_counts,
    splits,
    max_passes=100
):

    pass_number = 0
    total_accepted_moves = 0

    current_error = calculate_error(
        actual_counts,
        target_counts,
        frame_counts
    )

    error_history = [current_error]

    while pass_number < max_passes:

        # 1. Increment the pass number
        pass_number += 1

        # 2. Perform one local search pass
        current_error, accepted_moves = local_search_pass(
            video_assignments,
            video_class_counts,
            actual_counts,
            target_counts,
            frame_counts,
            splits
        )

        # 3. Update the total accepted moves
        total_accepted_moves += accepted_moves

        # 4. Store the new error in error_history
        error_history.append(current_error)

        # 5. Print the results of the current pass
        print(f"Pass {pass_number}: error = {current_error:.6f}, accepted moves = {accepted_moves}")

        # 6. Stop if no movements were accepted
        if accepted_moves == 0:
            print("No accepted moves, stopping local search.")
            break

    return current_error, total_accepted_moves, error_history


# Generate a random initial assignment
def initialize_assignment(
    video_class_counts,
    split_ratios
):

    video_assignments = {}
    actual_counts = defaultdict(Counter)

    splits = list(split_ratios.keys())

    # 1. Randomly assign each video to a split
    for video_name in sorted(video_class_counts.keys()):

        selected_split = random.choices(
            population=splits,
            weights=list(split_ratios.values()),
            k=1
        )[0]

        # Store the assignment
        video_assignments[video_name] = selected_split

        # Update the actual counts
        for class_name, count in video_class_counts[video_name].items():
            actual_counts[class_name][selected_split] += count

    return video_assignments, actual_counts

# Check that every class is represented in every split
def is_valid_assignment(actual_counts, classes, splits):

    for class_name in classes:
        for split_name in splits:
            if actual_counts[class_name][split_name] <= 0:
                print(f"Class '{class_name}' has no images in split '{split_name}'")
                return False

    return True

# Perform multiple random restarts
def random_restart_search(
    video_class_counts,
    split_ratios,
    target_counts,
    frame_counts,
    classes,
    num_restarts=100
):

    splits = list(split_ratios.keys())

    best_error = float("inf")
    best_assignments = None
    best_counts = None
    best_history = None

    valid_attempts = 0

    for attempt in range(num_restarts):

        # 1. Generate a random assignment
        assignments, counts = initialize_assignment(
            video_class_counts,
            split_ratios
        )

        # 2. Perform local search
        error, _, history = local_search(
            assignments,
            video_class_counts,
            counts,
            target_counts,
            frame_counts,
            splits
        )

        # 3. Check if the distribution is valid
        if is_valid_assignment(counts, classes, splits):
            valid_attempts += 1

            # 4. Update the best solution if necessary
            if error < best_error:
                best_error = error
                best_assignments = assignments.copy()
                best_counts = deepcopy(counts)
                best_history = history.copy()

                print(
                    f"Attempt {attempt + 1}: "
                    f"New best error = {best_error:.6f}"
                )

        else:
            print(f"Attempt {attempt + 1}: Invalid distribution, skipping.")

    return (
        best_assignments,
        best_counts,
        best_error,
        best_history,
        valid_attempts
    )

#TEST

# Run random restart optimization
random.seed(42)

(
    best_assignments,
    best_counts,
    best_error,
    best_history,
    valid_attempts
) = random_restart_search(
    video_class_counts,
    split_ratios,
    target_counts,
    frame_counts,
    classes,
    num_restarts=100
)

print("\nRandom restart results:")
print(f"Valid attempts: {valid_attempts}/100")

if best_assignments is None:
    print("No valid assignment found.")
else:
    print(f"Best error: {best_error:.6f}")
    print("Best error history:", best_history)

    print("\nBest distribution:")

    for split_name in splits:
        print(f"\n{split_name}:")

        for class_name in classes:
            actual = best_counts[class_name][split_name]
            target = target_counts[class_name][split_name]

            print(f"  {class_name}: {actual} / {target:.2f}")


# Validate the final assignment
assert best_assignments is not None, "No valid assignment found!"

assert set(best_assignments.keys()) == set(video_groups.keys()), \
    "Video assignment mismatch!"

assert all(split in splits for split in best_assignments.values()), \
    "Invalid split found!"

assert is_valid_assignment(best_counts, classes, splits), \
    "Invalid class distribution!"

# Verify image counts for each class
for class_name in classes:

    assigned_images = sum(
        best_counts[class_name][split_name]
        for split_name in splits
    )

    assert assigned_images == frame_counts[class_name], \
        f"Image count mismatch for {class_name}!"

# Independently reconstruct the image counts
verified_counts = defaultdict(Counter)

for video_name, split_name in best_assignments.items():

    for image_path, class_name in video_groups[video_name]:

        verified_counts[class_name][split_name] += 1

# Compare reconstructed counts with optimized counts
for class_name in classes:
    for split_name in splits:

        assert verified_counts[class_name][split_name] == \
            best_counts[class_name][split_name], \
            "Assignment and count mismatch!"

print("All consistency checks passed!")

# Store the videos belonging to each split
split_videos = defaultdict(set)

for video_name, split_name in best_assignments.items():

    split_videos[split_name].add(video_name)


# Verify that no video appears in multiple splits

# 1. Train and Validation
assert split_videos["train"].isdisjoint(
    split_videos["val"]
), "Train/Val video overlap!"

# 2. Train and Test
assert split_videos["train"].isdisjoint(
    split_videos["test"]
), "Train/Test video overlap!"

# 3. Validation and Test
assert split_videos["val"].isdisjoint(
    split_videos["test"]
), "Val/Test video overlap!"

print("No source video overlap detected!")

print("\nFinal dataset validation:")

for split_name in splits:

    total_images = sum(
        best_counts[class_name][split_name]
        for class_name in classes
    )

    percentage = total_images / sum(frame_counts.values()) * 100

    print(
        f"{split_name}: "
        f"{len(split_videos[split_name])} videos, "
        f"{total_images} images "
        f"({percentage:.2f}%)"
    )

#### START PHYSICAL FILE MOVEMENT

# Define the output directory
output_path = dataset_path.parent

# Prevent mixing new images with previous splits
for split_name in splits:
    if (output_path / split_name).exists():
        raise FileExistsError(
            f"Split directory already exists: {split_name}"
        )

# Create directories for each split and class
for split_name in splits:
    for class_name in classes:

        class_path = output_path / split_name / class_name

        class_path.mkdir(parents=True, exist_ok=True)

# Copy images to their assigned splits
def copy_dataset(
    video_groups,
    video_assignments,
    output_path
):

    copied_images = 0

    for video_name, split_name in video_assignments.items():

        for image_path, class_name in video_groups[video_name]:

            # 1. Construct the destination path
            dest_path = output_path / split_name / class_name / image_path.name

            # 2. Check that the destination does not exist
            if dest_path.exists():
                raise FileExistsError(f"File already exists: {dest_path}")

            # 3. Copy the image
            shutil.copy(image_path, dest_path)

            # 4. Increment the copied images counter
            copied_images += 1

    return copied_images

print("\nCopying dataset images...")

copied_images = copy_dataset(
    video_groups,
    best_assignments,
    output_path
)

assert copied_images == sum(frame_counts.values()), \
    "Copied image count mismatch!"

print(f"Successfully copied {copied_images} images!")

# Verify the physical dataset
print("\nVerifying physical dataset:")

physical_counts = defaultdict(Counter)
physical_split_videos = defaultdict(set)

for split_name in splits:

    for class_name in classes:

        class_path = output_path / split_name / class_name

        for image_path in class_path.iterdir():

            if image_path.is_file() and \
               image_path.suffix.lower() in {".jpg", ".jpeg"}:

                physical_counts[class_name][split_name] += 1

                video_name = image_path.name.rsplit("_frame_", 1)[0]

                physical_split_videos[split_name].add(video_name)

                assert best_assignments[video_name] == split_name, \
                    f"Image assigned to incorrect split: {image_path}"

        assert physical_counts[class_name][split_name] == \
            best_counts[class_name][split_name], \
            f"Physical count mismatch: {split_name}/{class_name}"

    total_images = sum(
        physical_counts[class_name][split_name]
        for class_name in classes
    )

    assert physical_split_videos[split_name] == split_videos[split_name], \
        f"Physical video mismatch: {split_name}"

    print(f"{split_name}: {total_images} images verified")

print("Physical dataset verification passed!")

# Create the reports directory
reports_path = output_path / "reports"
reports_path.mkdir(parents=True, exist_ok=True)

# Generate split summary report
with open(
    reports_path / "split_summary.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    # Write column names
    writer.writerow([
        "class_name",
        "split",
        "total_class_images",
        "target_images",
        "actual_images",
        "target_percentage",
        "actual_percentage",
        "difference"
    ])

    # Write one row per class and split
    for class_name in classes:

        total = frame_counts[class_name]

        for split_name in splits:

            target = target_counts[class_name][split_name]
            actual = best_counts[class_name][split_name]

            target_percentage = split_ratios[split_name] * 100
            actual_percentage = actual / total * 100

            writer.writerow([
                class_name,
                split_name,
                total,
                round(target, 2),
                actual,
                round(target_percentage, 2),
                round(actual_percentage, 2),
                round(actual - target, 2)
            ])

print("Generated split_summary.csv")

# Generate video assignments report
with open(
    reports_path / "video_assignments.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    # Write column names
    writer.writerow([
        "video_name",
        "split",
        "total_images"
    ] + classes)

    # Write one row per video
    for video_name in sorted(best_assignments.keys()):

        split_name = best_assignments[video_name]

        counts = video_class_counts[video_name]

        total_images = sum(counts.values())

        writer.writerow([
            video_name,
            split_name,
            total_images
        ] + [
            counts[class_name]
            for class_name in classes
        ])

print("Generated video_assignments.csv")

# Generate dataset manifest
with open(
    reports_path / "dataset_manifest.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    # Write column names
    writer.writerow([
        "image_name",
        "class_name",
        "video_name",
        "split",
        "original_path",
        "assigned_path"
    ])

    # Write one row per image
    for video_name in sorted(best_assignments.keys()):

        split_name = best_assignments[video_name]

        for image_path, class_name in video_groups[video_name]:

            assigned_path = (
                output_path
                / split_name
                / class_name
                / image_path.name
            )

            writer.writerow([
                image_path.name,
                class_name,
                video_name,
                split_name,
                image_path.relative_to(output_path).as_posix(),
                assigned_path.relative_to(output_path).as_posix()
            ])

print("Generated dataset_manifest.csv")

#Test
# Verify generated CSV reports
expected_rows = {
    "split_summary.csv": len(classes) * len(splits),
    "video_assignments.csv": len(video_groups),
    "dataset_manifest.csv": sum(frame_counts.values())
}

print("\nVerifying CSV reports:")

for filename, expected in expected_rows.items():

    with open(
        reports_path / filename,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.reader(file)

        # Skip the header
        next(reader)

        # Count data rows
        actual = sum(1 for row in reader)

    assert actual == expected, \
        f"Row count mismatch in {filename}!"

    print(f"{filename}: {actual} rows verified")

print("\nDataset preparation completed successfully!")