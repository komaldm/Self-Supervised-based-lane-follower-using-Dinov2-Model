import argparse
import random
import shutil
from pathlib import Path


TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.20
TEST_RATIO = 0.10

def main(args):
    """
    Split PNG files folderwise into: 70% train 20% validation 10% test

    Expected input structure:
        input_folder/
            rosbag_1/
                *.png
            rosbag_2/
                *.png
            ...

    Output structure:
        output_folder/
            train/
                rosbag_1/
                rosbag_2/
            validation/
                rosbag_1/
                rosbag_2/
            test/
                rosbag_1/
                rosbag_2/
    """
    input_folder = args.input_folder
    output_folder = args.output_folder
    seed = args.seed

    input_folder = Path(input_folder)
    output_folder = Path(output_folder)

    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_folder}")

    # Use a fixed seed so that the split can be reproduced.
    rng = random.Random(seed)

    # Get all rosbag directories
    rosbag_folders = sorted(folder for folder in input_folder.iterdir() if folder.is_dir())

    if len(rosbag_folders) == 0:
        print(f"No subfolders found in {input_folder}")
        return

    total_train = 0
    total_validation = 0
    total_test = 0

    for rosbag_folder in rosbag_folders:

        # Find PNG images
        images = sorted(rosbag_folder.glob("*.png"))

        number_images = len(images)

        if number_images == 0:
            print(f"Skipping '{rosbag_folder.name}': " "no PNG images found.")
            continue

        # Randomize filenames
        rng.shuffle(images)

        # Calculate split sizes
        number_train = int(number_images * TRAIN_RATIO)
        number_validation = int(number_images * VALIDATION_RATIO)

        # Assign the remaining images to test.
        # This guarantees that no image is lost because of rounding.
        number_test = (number_images - number_train - number_validation)

        # Split the list
        train_images = images[:number_train]

        validation_images = images[number_train:number_train + number_validation]
        test_images = images[number_train + number_validation:]

        splits = {
            "train": train_images,
            "validation": validation_images,
            "test": test_images,
        }

        # Create directories and copy images
        for split_name, split_images in splits.items():
            destination_folder = (output_folder / split_name / rosbag_folder.name)
            destination_folder.mkdir(parents=True, exist_ok=True)

            for image_path in split_images:
                destination_path = (destination_folder / image_path.name)

                shutil.copy2(image_path, destination_path)

        total_train += len(train_images)
        total_validation += len(validation_images)
        total_test += len(test_images)

        print(f"{rosbag_folder.name}: {number_images} images -> train={len(train_images)}, "
              f"validation={len(validation_images)}, test={len(test_images)}")

    print("\nDataset split completed.")
    print(f"Train:      {total_train} images")
    print(f"Validation: {total_validation} images")
    print(f"Test:       {total_test} images")
    print(f"Total:      {total_train + total_validation + total_test} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=("Split extracted rosbag PNG images into train, validation and test datasets."))
    parser.add_argument("input_folder", help=("Folder containing one subfolder per rosbag, for example: extracted_images"))
    parser.add_argument("output_folder", help=("Destination folder for the split dataset, for example: dataset"))
    parser.add_argument("--seed", type=int, default=42, help=("Random seed used to reproduce the same split (default: 42)"))
    args = parser.parse_args()
    main(args)