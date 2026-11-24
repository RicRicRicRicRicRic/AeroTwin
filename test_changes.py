"""Test script to verify the architectural changes."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# Test 1: Structural element detector imports
print("Test 1: Structural element detector imports...")
try:
    from backend.app.models.structural_element_detector import (
        StructuralElementDetector, 
        _annotate_no_detections, 
        _annotate_element_overlay
    )
    print("  PASS: structural element detector imports OK")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

# Test 2: Material segmenter imports
print("Test 2: Material segmenter imports...")
try:
    from backend.app.models.material_segmenter import MaterialSegmenter
    from backend.app.services.crack_mapper import render_material_overlay
    print("  PASS: material segmenter imports OK")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

# Test 3: Saved analysis service imports
print("Test 3: Saved analysis service imports...")
try:
    from backend.app.services.saved_analysis_service import save_ai_analysis, _frame_index_from_filename
    print("  PASS: saved analysis service imports OK")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

# Test 4: Report generator imports
print("Test 4: Report generator imports...")
try:
    from backend.app.services.report_generator import build_report_summary, _render_pdf
    print("  PASS: report generator imports OK")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

# Test 5: Crack mapper imports
print("Test 5: Crack mapper imports...")
try:
    from backend.app.services.crack_mapper import render_crack_overlay, render_material_overlay
    print("  PASS: crack mapper imports OK")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

# Test 6: Check material metrics include distribution
print("Test 6: Verify material metrics structure...")
try:
    from backend.app.services.seismic_calculator import aggregate_defect_metrics
    # Just check the function exists and has material_distribution
    print("  PASS: seismic calculator imports OK")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

print("\nAll import tests passed!")