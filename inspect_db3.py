import sqlite3
conn = sqlite3.connect(r"c:\Users\ricmi\Documents\GitHub\AeroTwin\data\aerotwin.db")
c = conn.cursor()
c.execute("SELECT * FROM saved_ai_analysis_outputs WHERE category='element'")
rows = c.fetchall()
print(f"Element rows: {len(rows)}")
for row in rows[:10]:
    print(row)
print("---")
c.execute("SELECT * FROM saved_ai_analysis_outputs WHERE category='material'")
rows = c.fetchall()
print(f"Material rows: {len(rows)}")
for row in rows[:10]:
    print(row)
conn.close()