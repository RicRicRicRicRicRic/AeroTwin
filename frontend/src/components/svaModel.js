/**
 * svaModel.js — framework-free presentation model for the SVA v3 nine-factor
 * assessment result.
 *
 * The backend is the single source of truth for every score, weight and
 * contribution. This module only maps the backend `result.factors` array onto
 * the rows, labels, colours and share values that `ScoreCard.jsx` renders, plus
 * a couple of display helpers. It is plain ESM (no JSX) so it can be unit
 * tested with Node's built-in test runner.
 */

/** Canonical order of the nine v3 factors (matches the backend audit trail). */
export const SVA_V3_FACTOR_ORDER = [
  'crack_severity',
  'element_criticality',
  'material_baseline',
  'structural_system',
  'site_conditions',
  'structural_irregularities',
  'stories',
  'year_built',
  'retrofit_status',
];

/** Display metadata per factor key (label, base weight, bar colour). */
export const SVA_V3_FACTOR_META = {
  crack_severity: { key: 'crack_severity', label: 'Crack Severity', weight: 0.25, colour: 'bg-rose-500' },
  element_criticality: { key: 'element_criticality', label: 'Element Criticality', weight: 0.15, colour: 'bg-red-600' },
  material_baseline: { key: 'material_baseline', label: 'Material Baseline', weight: 0.05, colour: 'bg-indigo-500' },
  structural_system: { key: 'structural_system', label: 'Structural System', weight: 0.15, colour: 'bg-sky-500' },
  site_conditions: { key: 'site_conditions', label: 'Site Conditions', weight: 0.1, colour: 'bg-amber-500' },
  structural_irregularities: { key: 'structural_irregularities', label: 'Structural Irregularities', weight: 0.15, colour: 'bg-fuchsia-500' },
  stories: { key: 'stories', label: 'Number of Stories', weight: 0.05, colour: 'bg-violet-500' },
  year_built: { key: 'year_built', label: 'Year Built', weight: 0.05, colour: 'bg-emerald-500' },
  retrofit_status: { key: 'retrofit_status', label: 'Seismic Retrofit Status', weight: 0.05, colour: 'bg-teal-500' },
};

/** Reverse lookup: backend display name -> factor key. */
const META_BY_LABEL = Object.values(SVA_V3_FACTOR_META).reduce((acc, meta) => {
  acc[meta.label] = meta;
  return acc;
}, {});

/** Sum of the nine base weights (exactly 1.00 for v3). */
export const SVA_V3_WEIGHT_TOTAL = SVA_V3_FACTOR_ORDER.reduce(
  (sum, key) => sum + SVA_V3_FACTOR_META[key].weight,
  0,
);

/**
 * Human-readable scoring-model label for the dashboard header.
 * v3 → "v3 (Nine-Factor Model)"; historical v2 → "v2"; missing → "legacy".
 */
export function scoringModelLabel(result) {
  const version = result && result.scoring_version;
  if (version === 'v3') return 'v3 (Nine-Factor Model)';
  if (version === 'v2') return 'v2 (Five-Factor Model)';
  if (!version) return 'legacy';
  return version;
}

function isAvailable(factor) {
  if (!factor) return false;
  if (factor.available === false) return false;
  return factor.value !== null && factor.value !== undefined;
}

/**
 * Map a backend `result.factors` array onto the display rows ScoreCard renders.
 *
 * Each row: { key, name, value, weight, contribution, share, available, colour }.
 * - `value`/`contribution` are null when the factor is unavailable.
 * - `share` is the factor's fraction of the total weighted contribution.
 * - v3 results (nine factors) render nine rows; historical v2 results (five
 *   factors) render their five rows unchanged.
 */
export function buildFactorRows(factors) {
  const list = Array.isArray(factors) ? factors : [];
  const totalContribution = list.reduce(
    (sum, factor) =>
      sum + (typeof factor.contribution === 'number' ? factor.contribution : 0),
    0,
  );

  return list.map((factor) => {
    const meta = META_BY_LABEL[factor.name] || {};
    const available = isAvailable(factor);
    const contribution =
      typeof factor.contribution === 'number' ? factor.contribution : null;
    const share =
      available && contribution != null && totalContribution > 0
        ? contribution / totalContribution
        : 0;
    return {
      key: meta.key || factor.name,
      name: factor.name,
      value: available ? factor.value : null,
      weight: typeof factor.weight === 'number' ? factor.weight : meta.weight ?? 0,
      contribution,
      share,
      available,
      colour: meta.colour || 'bg-slate-400',
    };
  });
}

/** Format a subscore/contribution for display, or an em dash when unavailable. */
export function formatFactorNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '—';
}

/** Format the assessment coverage percentage for display. */
export function formatCoverage(result) {
  const coverage = result && typeof result.coverage === 'number' ? result.coverage : 100;
  return `${coverage.toFixed(2)}%`;
}

export default {
  SVA_V3_FACTOR_ORDER,
  SVA_V3_FACTOR_META,
  SVA_V3_WEIGHT_TOTAL,
  scoringModelLabel,
  buildFactorRows,
  formatFactorNumber,
  formatCoverage,
};