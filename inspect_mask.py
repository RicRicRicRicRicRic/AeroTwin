import os
import cv2
import numpy as np

# Check material mask from job_24e60679 under Facade Inspection Example_2
mat_dir = r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\processed\material_masks\Facade Inspection Example_2\job_24e60679"
mask_file = os.path.join(mat_dir, "mask_000000.png")
print(f"Material mask path: {mask_file}")
print(f"Exists: {os.path.exists(mask_file)}")

if os.path.exists(mask_file):
    mask = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
    if mask is not None:
        print(f"Shape: {mask.shape}, dtype: {mask.dtype}")
        unique = np.unique(mask)
        print(f"Unique values count: {len(unique)}")
        print(f"Unique values (first 50): {unique[:50]}")
        print(f"Min: {mask.min()}, Max: {mask.max()}")
        if len(mask.shape) == 2:
            print("Grayscale (single channel)")
            # Count pixel occurrences per class ID
            value_counts = {}
            for v in unique:
                value_counts[int(v)] = int(np.sum(mask == v))
            print(f"Pixel counts per value: {value_counts}")
        else:
            print(f"Color ({mask.shape[2]} channels)")
    else:
        print("Failed to read mask")

# Check element mask from job_9ea0df3f
elem_dir = r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\processed\structural_elements\Facade Inspection Example_2\job_9ea0df3f"
mask_file2 = os.path.join(elem_dir, "mask_000000.png")
print(f"\nElement mask path: {mask_file2}")
print(f"Exists: {os.path.exists(mask_file2)}")

if os.path.exists(mask_file2):
    mask = cv2.imread(mask_file2, cv2.IMREAD_UNCHANGED)
    if mask is not None:
        print(f"Shape: {mask.shape}, dtype: {mask.dtype}")
        unique = np.unique(mask)
        print(f"Unique values count: {len(unique)}")
        print(f"Unique values (first 50): {unique[:50]}")
        print(f"Min: {mask.min()}, Max: {mask.max()}")
        if len(mask.shape) == 2:
            print("Grayscale (single channel)")
            value_counts = {}
            for v in unique:
                value_counts[int(v)] = int(np.sum(mask == v))
            print(f"Pixel counts per value: {value_counts}")
        else:
            print(f"Color ({mask.shape[2]} channels)")
    else:
        print("Failed to read element mask")