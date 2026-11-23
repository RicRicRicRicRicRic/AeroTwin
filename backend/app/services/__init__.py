"""Pipeline services: UAV preprocessing, crack mapping, defect metrics,
seismic calculation, report generation, and saved AI analysis persistence.

Service code must stay decoupled from API routing and frontend state.
"""

from .saved_analysis_service import (  # noqa: F401
    analysis_exists_for_job,
    get_analysis_outputs,
    get_saved_analysis,
    list_saved_analyses,
    save_ai_analysis,
)
