import sqlite3
import json

conn = sqlite3.connect(r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\aerotwin.db")
c = conn.cursor()

# Check element metrics from saved analysis
c.execute("SELECT * FROM saved_ai_analyses LIMIT 1")
row = c.fetchone()
if row:
    print("Saved analysis 1:")
    print(f"  element_metrics: {row[10]}")  # index 10 is element_metrics
    element_metrics = json.loads(row[10]) if row[10] else None
    if element_metrics:
        print(f"  element_damage_states: {element_metrics.get('element_damage_states', 'NOT FOUND')}")
        print(f"  total_elements: {element_metrics.get('total_elements', 'NOT FOUND')}")
        print(f"  elements_by_label: {element_metrics.get('elements_by_label', 'NOT FOUND')}")

conn.close()