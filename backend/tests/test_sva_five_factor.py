import sys
sys.path.insert(0,'.')
from backend.app.services.seismic_calculator import compute_sva_score

def test_sva_68():
    subs = {
        "crack_severity": 0.80,
        "element_criticality": 0.60,
        "material_baseline": 0.50,
        "stories": 0.80,
        "year_built": 0.60,
    }
    assert compute_sva_score(subs) == 68.5

def test_unavailable_normalization():
    subs = {"crack_severity": 0.80, "stories": 0.80, "year_built": 0.60}
    # weights 0.35+0.15+0.10=0.60
    expected = (0.80*0.35 + 0.80*0.15 + 0.60*0.10)/0.60*100
    assert abs(compute_sva_score(subs)-round(expected,2)) < 1e-9

if __name__ == "__main__":
    test_sva_68()
    test_unavailable_normalization()
    print("PASS")
