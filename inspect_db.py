import sqlite3
conn = sqlite3.connect(r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\aerotwin.db")
c = conn.cursor()

# Inspect relevant tables
for table in ['saved_ai_analyses', 'saved_ai_analysis_outputs', 'assessments', 'reports', 'building_profiles']:
    print(f"\n=== {table} schema ===")
    c.execute(f"PRAGMA table_info({table})")
    for row in c.fetchall():
        print(row)

conn.close()