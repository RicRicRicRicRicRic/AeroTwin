import sqlite3
import json

conn = sqlite3.connect(r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\aerotwin.db")
c = conn.cursor()

# Check material metrics from saved analysis
c.execute("SELECT * FROM saved_ai_analyses LIMIT 1")
row = c.fetchone()
if row:
    print("Saved analysis 1:")
    print(f"  material_metrics: {row[11]}")  # index 11 is material_metrics
    material_metrics = json.loads(row[11]) if row[11] else None
    if material_metrics:
        print(f"  material_distribution: {material_metrics.get('material_distribution', 'NOT FOUND')}")
        print(f"  dominant_materials: {material_metrics.get('dominant_materials', 'NOT FOUND')}")
    else:
        print("  material_metrics is None")

# Check more analyses
c.execute("SELECT id, material_metrics FROM saved_ai_analyses WHERE material_metrics IS NOT NULL LIMIT 5")
rows = c.fetchall()
print("\n=== Five saved analyses with material_metrics ===")
for r in rows:
    mid = json.loads(r[1]) if r[1] else None
    print(f"  Analysis {r[0]}: material_distribution={mid.get('material_distribution') if mid else 'N/A' if mid else 'N/A'}")

conn.close()