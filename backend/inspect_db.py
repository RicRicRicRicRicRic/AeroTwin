import sqlite3
import json
from pathlib import Path

db_path = Path(__file__).resolve().parent / 'data' / 'aerotwin.db'
db_path.parent.mkdir(parents=True, exist_ok=True)
conn = sqlite3.connect(str(db_path))

assessment_id = '793d3064bf954d328003d77da6ec609b'
row = conn.execute('SELECT * FROM assessments WHERE id = ?', (assessment_id,)).fetchone()

# Get params
params = json.loads(row[4])
print('Assessment params:')
for k, v in params.items():
    print(f'  {k}: {v}')

# Check profile
profile = conn.execute('SELECT * FROM building_profiles WHERE id = ?', (params['profile_id'],)).fetchone()
print(f'Profile ai_analysis_id: {profile[6]}')

# Check if profile's ai_analysis_id exists
saved = conn.execute('SELECT id FROM saved_ai_analyses WHERE id = ?', (profile[6],)).fetchone()
print(f'Profile AI analysis exists: {saved is not None}')

# Check if assessment's ai_analysis_id exists
assessment_ai = conn.execute('SELECT id FROM saved_ai_analyses WHERE id = ?', (params['ai_analysis_id'],)).fetchone()
print(f'Assessment AI analysis exists: {assessment_ai is not None}')

# Now check the actual saved analysis that has data
actual_ai_id = '047e0ff0d99d4ea890ef131893ba2280'
actual_saved = conn.execute(
    'SELECT id, crack_metrics, element_metrics, material_metrics, output_manifest FROM saved_ai_analyses WHERE id = ?',
    (actual_ai_id,)
).fetchone()

if actual_saved:
    print(f'\nActual saved analysis {actual_ai_id} exists!')
    cm = json.loads(actual_saved[1]) if actual_saved[1] else None
    em = json.loads(actual_saved[2]) if actual_saved[2] else None
    mm = json.loads(actual_saved[3]) if actual_saved[3] else None
    om = json.loads(actual_saved[4]) if actual_saved[4] else None
    print(f'crack_metrics: {cm}')
    print(f'element_metrics: {em}')
    print(f'material_metrics: {mm}')
    print(f'output_manifest: {om}')
else:
    print(f'Actual saved analysis {actual_ai_id} not found either!')

# List all saved analyses
print('\nAll saved analyses:')
rows = conn.execute('SELECT id, analysis_name, frames_processed FROM saved_ai_analyses').fetchall()
for r in rows:
    print(f'  {r[0]}: {r[1]} (frames={r[2]})')