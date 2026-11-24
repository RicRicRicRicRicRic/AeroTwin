#!/usr/bin/env python
"""Verify all key architectural changes are in place."""
import importlib
import sys

modules_to_check = [
    ("backend.app.models.structural_element_detector", 
     ["StructuralElementDetector", "_annotate_no_detections", "_annotate_element_overlay"]),
    ("backend.app.models.material_segmenter", 
     ["MaterialSegmenter", "DMS46_CLASS_DISPLAY_NAMES", "MATERIAL_CLASSES"]),
    ("backend.app.services.saved_analysis_service", 
     ["_frame_index_from_filename", "_CATEGORY_SUBDIRS"]),
    ("backend.app.services.report_generator", 
     ["_select_evidence_frame_scores", "_mask_evidence_score"]),
    ("backend.app.services.crack_mapper", 
     ["render_crack_overlay", "render_material_overlay"]),
    ("backend.app.services.seismic_calculator", 
     ["_material_consistency_factor", "aggregate_defect_metrics"]),
]

all_ok = True
for module_name, symbols in modules_to_check:
    try:
        mod = importlib.import_module(module_name)
        for sym in symbols:
            if not hasattr(mod, sym):
                print(f"  MISSING: {module_name}.{sym}")
                all_ok = False
            else:
                print(f"  OK: {module_name}.{sym}")
    except Exception as e:
        print(f"  ERROR: {module_name} - {e}")
        all_ok = False

print()
if all_ok:
    print("SUCCESS: All required modules and symbols are present.")
    sys.exit(0)
else:
    print("FAILURE: Some required modules or symbols are missing.")
    sys.exit(1)