import sqlite3
import cv2
import numpy as np
import os

conn = sqlite3.connect(r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\aerotwin.db")
c = conn.cursor()

# Check element mask sample - use absolute path from db
c.execute("SELECT * FROM saved_ai_analysis_outputs WHERE category='element' AND frame_reference='mask_000000'")
row = c.fetchone()
if row:
    # row[4] is original_path which is absolute from the job output
    mask_path = row[4]
    print(f"Mask path from DB: {mask_path}")
    print(f"File exists: {os.path.exists(mask_path)}")
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is not None:
            print(f"Mask shape: {mask.shape}, dtype: {mask.dtype}")
            print(f"Unique values: {np.unique(mask)}")
            print(f"Min: {mask.min()}, Max: {mask.max()}")
        else:
            print("Failed to read mask")
    else:
        print("Mask file does not exist on disk")

# Check material mask sample
c.execute("SELECT * FROM saved_ai_analysis_outputs WHERE category='material' AND frame_reference='mask_000000'")
row = c.fetchone()
if row:
    mask_path = row[4]
    print(f"\nMaterial mask path from DB: {mask_path}")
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

conn.close()