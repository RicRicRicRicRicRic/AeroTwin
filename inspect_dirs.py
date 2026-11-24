import os

base = r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\processed"

# List structural elements directories
print("=== Structural Elements ===")
if os.path.isdir(base):
    for stem in os.listdir(base):
        stem_path = os.path.join(base, stem)
        if os.path.isdir(stem_path):
            print(f"\n{stem}:")
            for job in os.listdir(stem_path):
                job_path = os.path.join(stem_path, job)
                if os.path.isdir(job_path):
                    files = os.listdir(job_path)
                    mask_files = [f for f in files if f.startswith("mask_")]
                    print(f"  {job}: {len(mask_files)} mask files, first few: {mask_files[:5]}")

# List material masks directories
print("\n=== Material Masks ===")
mat_base = os.path.join(base, "material_masks")
if os.path.isdir(mat_base):
    for stem in os.listdir(mat_base):
        stem_path = os.path.join(mat_base, stem)
        if os.path.isdir(stem_path):
            print(f"\n{stem}:")
            for job in os.listdir(stem_path):
                job_path = os.path.join(stem_path, job)
                if os.path.isdir(job_path):
                    files = os.listdir(job_path)
                    mask_files = [f for f in files if f.startswith("mask_")]
                    print(f"  {job}: {len(mask_files)} mask files, first few: {mask_files[:5]}")