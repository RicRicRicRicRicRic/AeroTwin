import sqlite3
import cv2
import numpy as np
import os

conn = sqlite3.connect(r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\aerotwin.db")
c = conn.cursor()

# Check element mask - find first element mask (not json)
c.execute("SELECT * FROM saved_ai_analysis_outputs WHERE category='element' AND file_type='png' LIMIT 1")
row = c.fetchone()
if row:
    mask_path = row[4]  # original_path
    print(f"Element original_path from DB: {mask_path}")
    print(f"File exists: {os.path.exists(mask_path)}")
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is not None:
            print(f"Mask shape: {mask.shape}, dtype: {mask.dtype}")
            print(f"Unique values: {np.unique(mask)}")
            print(f"Min: {mask.min()}, Max: {mask.max()}")
            # Check what unique values we have
            uniq = np.unique(mask)
            print(f"Unique integer values: {uniq.tolist()}")
        else:
            print("Failed to read mask")
    else:
        print("Element mask file does not exist on disk")
        # List what's in the directory
        elem_dir = os.path.dirname(mask_path)
        if os.path.exists(elem_dir):
            print(f"Directory contents: {os.listdir(elem_dir)}")

# Check material mask - find first material mask (not json)
c.execute("SELECT * FROM saved_ai_analysis_outputs WHERE category='material' AND file_type='png' LIMIT 1")
row = c.fetchone()
if row:
    mask_path = row[4]  # original_path
    print(f"\nMaterial original_path from DB: {mask_path}")
    print(f"File exists: {os.path.exists(mask_path)}")
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is not None:
            print(f"Mask shape: {mask.shape}, dtype: {mask.dtype}")
            unique = np.unique(mask)
            print(f"Unique values (first 30): {unique[:30]}")
            print(f"Min: {mask.min()}, Max: {mask.max()}")
            if len(mask.shape) == 2:
                print("Grayscale (single channel)")
            else:
                print(f"Color ({mask.shape[2]} channels)")
        else:
            print("Failed to read material mask")
    else:
        print("Material mask file does not exist on disk")
        # List what's in the directory
        mat_dir = os.path.dirname(mask_path)
        if os.path.exists(mat_dir):
            print(f"Directory contents: {os.listdir(mat_dir)}")

conn.close()