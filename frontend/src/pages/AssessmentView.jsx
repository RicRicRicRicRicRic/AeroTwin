import { useEffect, useState } from 'react';

import ScoreCard from '../components/ScoreCard.jsx';
import api, { waitForAssessment } from '../services/api.js';

// --- SVA v3 Building Profile option lists (values match the backend enums) ---
const STRUCTURAL_SYSTEM_OPTIONS = [
  ['rc_moment_frame', 'Reinforced Concrete Moment Frame'],
  ['rc_shear_wall', 'Reinforced Concrete Shear Wall System'],
  ['dual_system', 'Dual System (Frame + Shear Wall)'],
  ['steel_moment_frame', 'Steel Moment Frame'],
  ['steel_braced_frame', 'Steel Braced Frame'],
  ['reinforced_masonry', 'Reinforced Masonry'],
  ['unreinforced_masonry', 'Unreinforced Masonry Bearing Wall'],
  ['other', 'Other'],
  ['unknown', 'Unknown / Undocumented'],
];

const DUCTILITY_OPTIONS = [
  ['verified_ductile', 'Verified Ductile'],
  ['verified_non_ductile', 'Verified Non-Ductile'],
  ['unknown', 'Unknown / Undocumented'],
];

const SITE_CLASS_OPTIONS = [
  ['a', 'A – Hard Rock'],
  ['b', 'B – Rock'],
  ['c', 'C – Very Dense Soil / Soft Rock'],
  ['d', 'D – Stiff Soil'],
  ['e', 'E – Soft Soil'],
  ['f', 'F – Special Soil Conditions (requires site-specific evaluation)'],
  ['unknown', 'Unknown / Undocumented'],
];

const LIQUEFACTION_OPTIONS = [
  ['low', 'Low'],
  ['moderate', 'Moderate'],
  ['high', 'High'],
  ['unknown', 'Unknown / Undocumented'],
];

const IRREGULARITY_STATUS_OPTIONS = [
  ['assessed_none', 'Assessed – No Known Irregularities'],
  ['irregularities_identified', 'Irregularities Identified'],
  ['unknown', 'Unknown / Requires Verification'],
];

const IRREGULARITY_CHECKLIST = [
  'Soft Story',
  'Weak Story',
  'Vertical Structural Discontinuity',
  'Plan Irregularity',
  'Torsional Irregularity',
  'Short-Column Condition',
  'Other',
];

const RETROFIT_STATUS_OPTIONS = [
  ['comprehensive', 'Comprehensive Seismic Retrofit'],
  ['partial', 'Partial Seismic Retrofit'],
  ['none', 'No Known Seismic Retrofit'],
  ['unknown', 'Unknown / Undocumented'],
];

/**
 * Map the profile form's fields onto the backend's `BuildingProfileCreate`
 * schema (enum values, required `year_built`, `num_stories`). Empty select
 * values become `undefined` so they are omitted from the JSON payload.
 */
function buildProfilePayload(form) {
  const year = Number(form.year_built);
  const retrofitYear = Number(form.retrofit_year);
  const stories = Number(form.stories);
  return {
    name: (form.name || '').trim(),
    address: (form.address || '').trim() || undefined,
    year_built: Number.isFinite(year) ? year : undefined,
    num_stories: Number.isFinite(stories) && stories >= 1 ? Math.round(stories) : 1,
    ai_analysis_id: (form.ai_analysis_id || '').trim() || undefined,
    // SVA v3 — Structural System
    structural_system: form.structural_system || undefined,
    ductility_class: form.ductility_class || undefined,
    structural_system_notes: (form.structural_system_notes || '').trim() || undefined,
    // SVA v3 — Site Conditions
    site_class: form.site_class || undefined,
    liquefaction_susceptibility: form.liquefaction_susceptibility || undefined,
    site_notes: (form.site_notes || '').trim() || undefined,
    // SVA v3 — Structural Irregularities
    irregularity_status: form.irregularity_status || undefined,
    irregularities: Array.isArray(form.irregularities) ? form.irregularities : [],
    irregularity_notes: (form.irregularity_notes || '').trim() || undefined,
    // SVA v3 — Seismic Retrofit Status
    retrofit_status: form.retrofit_status || undefined,
    retrofit_year:
      Number.isFinite(retrofitYear) && retrofitYear >= 1800 && retrofitYear <= 2100
        ? Math.round(retrofitYear)
        : undefined,
    retrofit_description: (form.retrofit_description || '').trim() || undefined,
    retrofit_documentation: (form.retrofit_documentation || '').trim() || undefined,
  };
}

export default function AssessmentView() {
  const [profiles, setProfiles] = useState([]);
  const [selectedProfileId, setSelectedProfileId] = useState('');
  const [assessments, setAssessments] = useState([]);
  const [selectedAssessment, setSelectedAssessment] = useState(null);
  const [savedAnalyses, setSavedAnalyses] = useState([]);

  // New profile form
  const [profileForm, setProfileForm] = useState({
    name: 'Metropolitan Tower Block B',
    address: '450 Seismic Way, Sector 4',
    year_built: 1985,
    stories: 12,
    ai_analysis_id: '',
    // SVA v3 — Structural System
    structural_system: '',
    ductility_class: '',
    structural_system_notes: '',
    // SVA v3 — Site Conditions
    site_class: '',
    liquefaction_susceptibility: '',
    site_notes: '',
    // SVA v3 — Structural Irregularities
    irregularity_status: '',
    irregularities: [],
    irregularity_notes: '',
    // SVA v3 — Seismic Retrofit Status
    retrofit_status: '',
    retrofit_year: '',
    retrofit_description: '',
    retrofit_documentation: '',
  });

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  // The AI analysis linked to the currently selected building profile (Section 1).
  // Section 2 displays this analysis's read-only defect metrics automatically.
  const selectedProfile = profiles.find((p) => p.id === selectedProfileId) || null;
  const linkedAnalysisId = selectedProfile?.ai_analysis_id || null;
  const linkedAnalysis =
    savedAnalyses.find((a) => a && a.id === linkedAnalysisId) || null;
  const readOnlyMetrics = linkedAnalysis?.crack_metrics || {};

  // Derive a human-readable reason why the Run button is disabled.
  let disabledReason = '';
  if (loading) {
    disabledReason = 'Loading building profiles and saved analyses...';
  } else if (!selectedProfileId) {
    disabledReason = 'Select or create a building profile first.';
  } else if (!linkedAnalysisId) {
    disabledReason =
      'No completed AI inspection analysis is linked to this building profile. Link an inspection analysis before running the seismic assessment.';
  } else if (!linkedAnalysis) {
    disabledReason =
      'The linked AI analysis could not be found. It may have been deleted or is unavailable. Please relink an analysis.';
  } else if (
    !readOnlyMetrics ||
    typeof readOnlyMetrics.frames_analyzed === 'undefined' ||
    readOnlyMetrics.frames_analyzed <= 0
  ) {
    disabledReason =
      'The linked AI analysis has no crack-mapping metrics. Re-run crack mapping and save the analysis first.';
  }
  const [statusMessage, setStatusMessage] = useState('');

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        await Promise.all([loadInitialData(), loadSavedAnalyses()]);
      } catch (err) {
        console.error(err);
      }
      if (!cancelled) setLoading(false);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  async function loadInitialData() {
    try {
      const [pList, aList] = await Promise.all([
        api.listBuildingProfiles().catch(() => []),
        api.listAssessments().catch(() => []),
      ]);
      setProfiles(pList);
      setAssessments(aList);
      if (pList.length > 0) setSelectedProfileId(pList[0].id);
      if (aList.length > 0) setSelectedAssessment(aList[0]);
    } catch (err) {
      console.error(err);
    }
  }

  async function loadSavedAnalyses() {
    try {
      const list = await api.listSavedAnalyses().catch(() => []);
      setSavedAnalyses(Array.isArray(list) ? list : []);
    } catch (err) {
      console.error(err);
    }
  }

  function toggleIrregularity(item) {
    setProfileForm((prev) => {
      const current = new Set(prev.irregularities || []);
      if (current.has(item)) {
        current.delete(item);
      } else {
        current.add(item);
      }
      return { ...prev, irregularities: Array.from(current) };
    });
  }

  async function handleCreateProfile(e) {
    e.preventDefault();
    setError(null);
    const name = (profileForm.name || '').trim();
    const year = Number(profileForm.year_built);
    if (!name) {
      setError('Building name is required.');
      return;
    }
    if (!Number.isFinite(year) || year < 1800 || year > 2100) {
      setError('Enter a valid year built (1800–2100).');
      return;
    }
    const stories = Number(profileForm.stories);
    if (!Number.isFinite(stories) || stories < 1) {
      setError('Number of stories must be at least 1.');
      return;
    }
    setBusy(true);
    try {
      const created = await api.createBuildingProfile(buildProfilePayload(profileForm));
      setProfiles((prev) => [created, ...prev]);
      setSelectedProfileId(created.id);
      setStatusMessage(`Created profile: ${created.name}`);
      loadSavedAnalyses();
    } catch (err) {
      const detail = err?.detail;
      const message =
        typeof detail === 'string'
          ? detail
          : Array.isArray(detail)
          ? detail.map((d) => d?.msg || JSON.stringify(d)).join('; ')
          : err?.message || 'Failed to save building profile.';
      setError(message);
    } finally {
      setBusy(false);
    }
  }

  async function handleRunAssessment() {
    if (!selectedProfileId) {
      setError('Select or create a building profile first.');
      return;
    }
    const analysisId = linkedAnalysisId || undefined;
    if (!analysisId) {
      setError(
        'No completed AI inspection analysis is linked to this building profile. Link an inspection analysis before running the seismic assessment.'
      );
      return;
    }
    const analysis = savedAnalyses.find((a) => a.id === analysisId);
    if (!analysis) {
      setError(
        'The linked AI analysis was not found. Please relink an analysis.'
      );
      return;
    }
    const crackMetrics = analysis.crack_metrics || {};
    const framesAnalyzed = Number(crackMetrics.frames_analyzed || 0);
    if (!framesAnalyzed || framesAnalyzed <= 0) {
      setError(
        'The linked AI analysis has no crack-mapping metrics. Re-run crack mapping and save the analysis first.'
      );
      return;
    }
    setBusy(true);
    setError(null);
    setStatusMessage('Evaluating seismic vulnerability...');
    try {
      const created = await api.createAssessment({
        building_profile_id: selectedProfileId,
        ai_analysis_id: analysisId,
      });
      const finished = await waitForAssessment(created.assessment_id);
      setSelectedAssessment(finished);
      setAssessments((prev) => [finished, ...prev.filter((a) => a.assessment_id !== finished.assessment_id)]);
      setStatusMessage('Seismic assessment completed successfully.');
    } catch (err) {
      setError(err.message || 'Assessment failed. Please try again.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-slate-900">Seismic Vulnerability Assessment</h1>
        <p className="text-xs text-slate-500">
          Combine structural building characteristics with AI-extracted visual defect metrics.
        </p>
      </header>

      {statusMessage && (
        <div className="rounded-lg bg-emerald-50 px-4 py-2 text-xs font-medium text-emerald-800">
          {statusMessage}
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-2 text-xs text-red-700">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="space-y-6">
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-800">1 · Building Profile</h2>
            <div className="mt-3">
              <label className="text-xs font-medium text-slate-600">Select Existing Asset</label>
              <select
                value={selectedProfileId}
                onChange={(e) => setSelectedProfileId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 p-2 text-xs"
              >
                <option value="">-- Choose Profile --</option>
                {profiles.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} (built {p.year_built})
                  </option>
                ))}
              </select>
            </div>

            <details className="mt-4 rounded-lg bg-slate-50 p-3 text-xs text-slate-700">
              <summary className="cursor-pointer font-medium text-slate-600">
                + Add New Building Profile
              </summary>
              <form onSubmit={handleCreateProfile} className="mt-3 space-y-2">
                <div>
                  <label className="block text-[11px] text-slate-500">Building Name</label>
                  <input
                    type="text"
                    required
                    value={profileForm.name}
                    onChange={(e) => setProfileForm({ ...profileForm, name: e.target.value })}
                    className="w-full rounded border border-slate-300 p-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-500">Address</label>
                  <input
                    type="text"
                    value={profileForm.address}
                    onChange={(e) => setProfileForm({ ...profileForm, address: e.target.value })}
                    className="w-full rounded border border-slate-300 p-1.5 text-xs"
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[11px] text-slate-500">Year Built</label>
                    <input
                      type="number"
                      value={profileForm.year_built}
                      onChange={(e) =>
                        setProfileForm({
                          ...profileForm,
                          year_built: parseInt(e.target.value) || 1990,
                        })
                      }
                      className="w-full rounded border border-slate-300 p-1.5 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-500">Stories</label>
                    <input
                      type="number"
                      value={profileForm.stories}
                      onChange={(e) =>
                        setProfileForm({ ...profileForm, stories: parseInt(e.target.value) || 1 })
                      }
                      className="w-full rounded border border-slate-300 p-1.5 text-xs"
                    />
                  </div>
                </div>

                {/* SVA v3 — Structural System */}
                <details className="rounded-lg border border-slate-200 bg-white p-2">
                  <summary className="cursor-pointer text-[11px] font-medium text-slate-600">
                    Structural System
                  </summary>
                  <div className="mt-2 space-y-2">
                    <div>
                      <label className="block text-[11px] text-slate-500">Structural System</label>
                      <select
                        value={profileForm.structural_system}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, structural_system: e.target.value })
                        }
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      >
                        <option value="">-- Select Structural System --</option>
                        {STRUCTURAL_SYSTEM_OPTIONS.map(([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">
                        Ductility / Detailing Classification
                      </label>
                      <select
                        value={profileForm.ductility_class}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, ductility_class: e.target.value })
                        }
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      >
                        <option value="">-- Select Ductility --</option>
                        {DUCTILITY_OPTIONS.map(([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ))}
                      </select>
                      <p className="mt-0.5 text-[10px] text-slate-400">
                        Ductility is never inferred from material, age, or exterior AI detections.
                      </p>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">
                        Supporting Documentation / Structural Plans
                      </label>
                      <input
                        type="text"
                        value={profileForm.structural_system_notes}
                        onChange={(e) =>
                          setProfileForm({
                            ...profileForm,
                            structural_system_notes: e.target.value,
                          })
                        }
                        placeholder="e.g. Structural drawings dated 1985, ref A-201"
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      />
                    </div>
                  </div>
                </details>

                {/* SVA v3 — Site Conditions */}
                <details className="rounded-lg border border-slate-200 bg-white p-2">
                  <summary className="cursor-pointer text-[11px] font-medium text-slate-600">
                    Site Conditions
                  </summary>
                  <div className="mt-2 space-y-2">
                    <div>
                      <label className="block text-[11px] text-slate-500">Site Class</label>
                      <select
                        value={profileForm.site_class}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, site_class: e.target.value })
                        }
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      >
                        <option value="">-- Select Site Class --</option>
                        {SITE_CLASS_OPTIONS.map(([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ))}
                      </select>
                      <p className="mt-0.5 text-[10px] text-slate-400">
                        Site class is not guessed from the building address. Class F requires
                        site-specific engineering evaluation.
                      </p>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">
                        Liquefaction Susceptibility
                      </label>
                      <select
                        value={profileForm.liquefaction_susceptibility}
                        onChange={(e) =>
                          setProfileForm({
                            ...profileForm,
                            liquefaction_susceptibility: e.target.value,
                          })
                        }
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      >
                        <option value="">-- Select Liquefaction Susceptibility --</option>
                        {LIQUEFACTION_OPTIONS.map(([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">
                        Supporting Information / Geotechnical Report
                      </label>
                      <input
                        type="text"
                        value={profileForm.site_notes}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, site_notes: e.target.value })
                        }
                        placeholder="e.g. Geotechnical report GT-2021-04"
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      />
                    </div>
                  </div>
                </details>

                {/* SVA v3 — Structural Irregularities */}
                <details className="rounded-lg border border-slate-200 bg-white p-2">
                  <summary className="cursor-pointer text-[11px] font-medium text-slate-600">
                    Structural Irregularities
                  </summary>
                  <div className="mt-2 space-y-2">
                    <div>
                      <label className="block text-[11px] text-slate-500">Assessment Status</label>
                      <select
                        value={profileForm.irregularity_status}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, irregularity_status: e.target.value })
                        }
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      >
                        <option value="">-- Select Assessment Status --</option>
                        {IRREGULARITY_STATUS_OPTIONS.map(([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">
                        Irregularities (user-confirmed; not inferred from AI detections)
                      </label>
                      <div className="mt-1 grid grid-cols-2 gap-1">
                        {IRREGULARITY_CHECKLIST.map((item) => (
                          <label key={item} className="flex items-center gap-1 text-[11px] text-slate-600">
                            <input
                              type="checkbox"
                              checked={(profileForm.irregularities || []).includes(item)}
                              onChange={() => toggleIrregularity(item)}
                              className="h-3 w-3 rounded border-slate-300"
                            />
                            {item}
                          </label>
                        ))}
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">Notes</label>
                      <input
                        type="text"
                        value={profileForm.irregularity_notes}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, irregularity_notes: e.target.value })
                        }
                        placeholder="Optional notes"
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      />
                    </div>
                  </div>
                </details>

                {/* SVA v3 — Seismic Retrofit Status */}
                <details className="rounded-lg border border-slate-200 bg-white p-2">
                  <summary className="cursor-pointer text-[11px] font-medium text-slate-600">
                    Seismic Retrofit Status
                  </summary>
                  <div className="mt-2 space-y-2">
                    <div>
                      <label className="block text-[11px] text-slate-500">Retrofit Status</label>
                      <select
                        value={profileForm.retrofit_status}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, retrofit_status: e.target.value })
                        }
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      >
                        <option value="">-- Select Retrofit Status --</option>
                        {RETROFIT_STATUS_OPTIONS.map(([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ))}
                      </select>
                      <p className="mt-0.5 text-[10px] text-slate-400">
                        Only documented structural strengthening qualifies. Renovations,
                        repainting, or architectural improvements do not count.
                      </p>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-[11px] text-slate-500">
                          Year of Last Retrofit
                        </label>
                        <input
                          type="number"
                          value={profileForm.retrofit_year}
                          onChange={(e) =>
                            setProfileForm({ ...profileForm, retrofit_year: e.target.value })
                          }
                          placeholder="Optional"
                          className="w-full rounded border border-slate-300 p-1.5 text-xs"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] text-slate-500">
                          Supporting Documentation
                        </label>
                        <input
                          type="text"
                          value={profileForm.retrofit_documentation}
                          onChange={(e) =>
                            setProfileForm({
                              ...profileForm,
                              retrofit_documentation: e.target.value,
                            })
                          }
                          placeholder="Optional — retrofit factor not scored without documentation"
                          className="w-full rounded border border-slate-300 p-1.5 text-xs"
                        />
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">
                        Retrofit Description
                      </label>
                      <input
                        type="text"
                        value={profileForm.retrofit_description}
                        onChange={(e) =>
                          setProfileForm({ ...profileForm, retrofit_description: e.target.value })
                        }
                        placeholder="Optional"
                        className="w-full rounded border border-slate-300 p-1.5 text-xs"
                      />
                    </div>
                  </div>
                </details>

                {/* Select Saved AI Analysis */}
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Select Saved AI Analysis
                  </label>
                  <select
                    value={profileForm.ai_analysis_id}
                    onChange={(e) =>
                      setProfileForm({ ...profileForm, ai_analysis_id: e.target.value })
                    }
                    disabled={busy}
                    className="w-full rounded border border-slate-300 p-1.5 text-xs focus:ring-2 focus:ring-sky-500"
                  >
                    <option value="">-- No AI Analysis Linked --</option>
                    {savedAnalyses.filter(Boolean).map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.analysis_name} — {a.inspection_date}{' '}
                        <span className="text-[10px] text-slate-500 font-mono">
                          ({a.source_video_filename} · {a.frames_processed} frames)
                        </span>
                      </option>
                    ))}
                  </select>
                  {savedAnalyses.length === 0 && (
                    <p className="mt-1 text-[10px] text-slate-400">
                      No completed saved AI analyses available. Save one from the Inspection Pipeline first.
                    </p>
                  )}
                  {profileForm.ai_analysis_id && (
                    <div className="mt-1 text-[10px] text-sky-600 font-medium">
                      Linked: {savedAnalyses.find((a) => a.id === profileForm.ai_analysis_id)?.analysis_name}
                    </div>
                  )}
                </div>

                <button
                  type="submit"
                  disabled={busy}
                  className="mt-2 w-full rounded bg-sky-600 py-1.5 font-medium text-white hover:bg-sky-700 disabled:opacity-50"
                >
                  Save Building Profile
                </button>
              </form>
            </details>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-800">2 · Defect Quantification Input</h2>
            <p className="mt-1 text-xs text-slate-500">
              Visual damage metrics aggregated from UAV crack mapping.
            </p>

            {/* AI analysis linked to the selected building profile — read-only */}{
              linkedAnalysisId && linkedAnalysis ? (
                <>
                  <div className="mt-2 mb-3 bg-slate-50 rounded-lg p-3">
                    <div className="text-xs font-medium text-slate-600 mb-1">
                      Linked AI Inspection Analysis
                    </div>
                    <div className="text-xs text-slate-700">
                      <div className="mb-1">
                        <strong>Name:</strong> {linkedAnalysis.analysis_name}
                      </div>
                      <div className="mb-1">
                        <strong>Inspection Date:</strong>{' '}
                        {linkedAnalysis.inspection_date}
                      </div>
                      <div className="mb-1">
                        <strong>Source Video:</strong>{' '}
                        {linkedAnalysis.source_video_filename}
                      </div>
                      <div className="mb-1">
                        <strong>Frames Processed:</strong>{' '}
                        {linkedAnalysis.frames_processed}
                      </div>
                    </div>
                  </div>

                  <div className="mt-3 grid grid-cols-2 gap-3 text-xs bg-slate-50 rounded-lg p-3">
                    <div>
                      <label className="block text-[11px] text-slate-500">Frames Analyzed</label>
                      <div className="mt-1 font-mono text-slate-800">
                        {readOnlyMetrics.frames_analyzed ?? '—'}
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">Frames With Cracks</label>
                      <div className="mt-1 font-mono text-slate-800">
                        {readOnlyMetrics.frames_with_cracks ?? '—'}
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">Mean Area Ratio (%)</label>
                      <div className="mt-1 font-mono text-slate-800">
                        {readOnlyMetrics.mean_area_ratio != null
                          ? Number(readOnlyMetrics.mean_area_ratio).toFixed(4)
                          : '—'}
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500">Mean Crack Width (px)</label>
                      <div className="mt-1 font-mono text-slate-800">
                        {readOnlyMetrics.mean_width_px != null
                          ? Number(readOnlyMetrics.mean_width_px).toFixed(3)
                          : '—'}
                      </div>
                    </div>
                  </div>
                  <p className="mt-2 text-[10px] text-slate-400">
                    Metrics are read-only and sourced automatically from the AI inspection analysis linked to this building profile. They cannot be edited here.
                  </p>
                </>
              ) : linkedAnalysisId ? (
                <p className="mt-3 text-[10px] text-amber-700 font-medium">
                  The linked AI analysis could not be found. It may have been deleted or is unavailable. Please relink an analysis.
                </p>
              ) : (
                <p className="mt-3 text-[10px] text-slate-400">
                  No AI analysis is linked to this building profile. Link one in the Add New Building Profile form or edit the profile to associate an analysis.
                </p>
              )
            }

            <button
              onClick={handleRunAssessment}
              disabled={
                busy ||
                !selectedProfileId ||
                !linkedAnalysisId ||
                !linkedAnalysis ||
                !readOnlyMetrics.frames_analyzed
              }
              className="mt-4 w-full rounded-lg bg-sky-600 py-2.5 text-xs font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
            >
              {busy ? 'Evaluating...' : 'Run Seismic Vulnerability Engine'}
            </button>
            {disabledReason && (
              <p className="mt-2 text-[10px] text-amber-700 font-medium">
                {disabledReason}
              </p>
            )}
          </section>
        </div>
        <div className="space-y-6">
          <ScoreCard assessment={selectedAssessment} />

          {assessments.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Assessment History
              </h3>
              <div className="mt-2 divide-y divide-slate-100">
                {assessments.map((a) => (
                  <div
                    key={a.assessment_id}
                    onClick={() => setSelectedAssessment(a)}
                    className={`flex cursor-pointer items-center justify-between py-2 text-xs hover:bg-slate-50 ${
                      selectedAssessment?.assessment_id === a.assessment_id
                        ? 'font-semibold text-sky-700'
                        : 'text-slate-700'
                    }`}
                  >
                    <div>
                      <div>{a.building_name}</div>
                      <div className="font-mono text-[10px] text-slate-400">
                        {String(a.assessment_id).slice(0, 8)} · {a.created_at}
                      </div>
                    </div>
                    <span className="font-mono font-bold">
                      {a.result?.vulnerability_score?.toFixed(1) ?? '—'}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

