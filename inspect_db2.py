import sqlite3
conn = sqlite3.connect(r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\aerotwin.db")
c = conn.cursor()
c.execute("SELECT * FROM saved_ai_analysis_outputs")
rows = c.fetchall()
print(f"Total rows: {len(rows)}")
for row in rows[:30]:
    print(row)
conn.close()