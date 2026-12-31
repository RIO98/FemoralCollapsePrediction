import matplotlib.pyplot as plt
import numpy as np
import torch

_necrosis_lookup = {
    0: [0, 0, 0],  # background or no class
    1: [255, 0, 0],  # red for class 1
    2: [0, 255, 0],  # green for class 2
    3: [0, 0, 255]  # blue for class 3
}



def apply_color_overlay(image, overlay, color_lookup):
    # Ensure image is in the range [0, 1]
    if image.max() > 1.0:
        image = image / 255.0

    # Create an RGB image from the grayscale image
    image_rgb = np.stack([image] * 3, axis=-1)

    # Initialize overlay color image
    overlay_color = np.zeros_like(image_rgb)

    # Apply colors based on the lookup table
    for class_index, color in color_lookup.items():
        mask = overlay == class_index
        for c in range(3):  # Apply color to each channel
            overlay_color[:, :, c][mask] = color[c]

    # Blend the image and the overlay
    alpha = 0.5
    blended = (1 - alpha) * image_rgb + alpha * overlay_color / 255.0
    return blended


def visualize_and_save(vis_data, save_path, epoch, lookup_table=None, skip_slicing=False):
    if lookup_table is None:
        lookup_table = _necrosis_lookup
    concatenated_images = []
    for i, data in enumerate(vis_data):
        if not skip_slicing:
            image = data["image"].cpu().numpy().squeeze()
            label = data["label"].cpu().numpy().squeeze()
            prediction = torch.argmax(data["prediction"], dim=1).cpu().numpy().squeeze()

            mid_slice = image.shape[2] // 2

            image_slice = image[:, :, mid_slice]
            label_slice = label[:, :, mid_slice]
            prediction_slice = prediction[:, :, mid_slice]
        else:
            image_slice = data["image"]
            label_slice = data["label"]
            prediction_slice = data["prediction"]

        denom = image_slice.max() - image_slice.min()
        image_slice_normalized = (image_slice - image_slice.min()) / denom if denom > 0 else np.zeros_like(image_slice)

        image_with_pred_overlay = apply_color_overlay(image_slice_normalized, prediction_slice, lookup_table)
        image_with_label_overlay = apply_color_overlay(image_slice_normalized, label_slice, lookup_table)

        temp_concatenated = np.concatenate((
            image_slice_normalized[..., np.newaxis].repeat(3, axis=-1),  # Convert to RGB for visualization
            np.stack([prediction_slice] * 3, axis=-1),  # Convert to RGB for visualization
            image_with_pred_overlay,
            np.stack([label_slice] * 3, axis=-1),  # Convert to RGB for visualization
            image_with_label_overlay
        ), axis=-2)
        concatenated_images.append(temp_concatenated)

    concatenated = np.concatenate(concatenated_images, axis=0)

    plt.figure(figsize=(10, 16), dpi=200)
    plt.imshow(concatenated, interpolation="nearest")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{save_path}/epoch_{epoch}_concat.png", bbox_inches='tight', pad_inches=0)
    plt.close()
