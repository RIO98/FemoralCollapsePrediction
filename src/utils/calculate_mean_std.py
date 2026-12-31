import multiprocessing as mp
import os
from glob import glob

import SimpleITK as sitk
import numpy as np


def read_mean_std_from_file(file_path):
    """
    Reads a text file and extracts the mean and standard deviation values
    from a line formatted as "Mean: <value>, Std: <value> in <number> images."

    Args:
        file_path (str): Path to the text file containing the line.

    Returns:
        mean (float): The extracted mean value.
        std (float): The extracted standard deviation value.
    """
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("Mean:"):
                # Split the line to extract values
                parts = line.split(',')
                mean_str = parts[0].split(':')[1].strip()
                std_str = parts[1].split(':')[1].split('in')[0].strip()

                # Convert strings to float
                mean = float(mean_str)
                std = float(std_str)
                return mean, std

    raise ValueError("Line with mean and std not found in the file.")


def calculate_mean_std_mhd_single(image_path):
    image = sitk.ReadImage(image_path)
    image_array = sitk.GetArrayFromImage(image)

    return image_array


def calculate_mean_std_mhd(image_paths):
    """
    Calculate the mean and standard deviation of a list of grayscale MHD images using Welford's method.

    Args:
        image_paths (list of str): List of file paths to the MHD images.

    Returns:
        mean (float): Mean pixel value across all images.
        std (float): Standard deviation of pixel values across all images.
    """
    mean = 0.0
    M2 = 0.0
    total_pixels = 0

    # use multiprocessing to speed up the process
    args = [(image_path,) for image_path in image_paths]
    with mp.Pool(max(1, mp.cpu_count() - 1)) as pool:
        image_arrays = pool.starmap(calculate_mean_std_mhd_single, args)

    for image_array in image_arrays:
        n = image_array.size
        total_pixels += n
        delta = image_array - mean
        mean += np.sum(delta) / total_pixels
        M2 += np.sum(delta * (image_array - mean))

    variance = M2 / total_pixels
    std = np.sqrt(variance)

    return mean, std


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compute training-set MHD intensity mean and std.")
    parser.add_argument("--image_root", type=str, required=True, help="Root directory containing case folders.")
    parser.add_argument("--split_file", type=str, required=True, help="Path to train.txt listing case IDs.")
    parser.add_argument("--volume_name", type=str, default="raw_mri_cropped.mhd", help="Volume filename inside each case folder.")
    args = parser.parse_args()

    patients = set(np.loadtxt(args.split_file, dtype=str).tolist())
    all_patients = glob(os.path.join(args.image_root, "*", args.volume_name))
    data = [p for p in all_patients if os.path.basename(os.path.dirname(p)) in patients]
    print(f"Found {len(data)} images.")

    mean, std = calculate_mean_std_mhd(data)
    print(f"Mean: {mean}, Std: {std} in {len(data)} images.")

    save_path = os.path.join(os.path.dirname(args.split_file), "mean_std.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"Mean: {mean}, Std: {std} in {len(data)} images.")

    read_mean, read_std = read_mean_std_from_file(save_path)
    print(f"Read mean: {read_mean}, Read std: {read_std}")


if __name__ == "__main__":
    main()
