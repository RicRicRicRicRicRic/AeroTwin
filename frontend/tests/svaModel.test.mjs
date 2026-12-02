/**
 * Frontend tests for the SVA v3 nine-factor presentation model.
 *
 * Run with: npm test   (node --test)
 *
 * These tests exercise the exact data ScoreCard renders: the nine-factor
 * metadata, the display rows built from the backend `result.factors` payload,
 * unavailable-factor handling, the scoring-model label, and coverage
 * formatting. No score is hardcoded in the component — the backend is the
 * source of truth — so the tests assert the mapping, not invented values.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  SVA_V3_FACTOR_ORDER,
  SVA_V3_FACTOR_META,
  SVA_V3_WEIGHT_TOTAL,
  buildFactorRows,
  formatCoverage,
  formatFactorNumber,
  scoringModelLabel,
} from '../src/components/svaModel.js';

/** The task's hypothetical nine-factor result (all available → SVA 0.6850). */
function hypotheticalFactors() {
  return [
    { name: 'Crack Severity', value: 0.8, weight: 0.25, contribution: 0.2, available: true, normalized_weight: 0.25 },
    { name: 'Element Criticality', value: 0.6, weight: 0.15, contribution: 0.09, available: true, normalized_weight: 0.15 },
    { name: 'Material Baseline', value: 0.5, weight: 0.05, contribution: 0.025, available: true, normalized_weight: 0.05 },
    { name: 'Structural System', value: 0.6, weight: 0.15, contribution: 0.09, available: true, normalized_weight: 0.15 },
    { name: 'Site Conditions', value: 0.65, weight: 0.1, contribution: 0.065, available: true, normalized_weight: 0.1 },
    { name: 'Structural Irregularities', value: 0.8, weight: 0.15, contribution: 0.12, available: true, normalized_weight: 0.15 },
    { name: 'Number of Stories', value: 0.8, weight: 0.05, contribution: 0.04, available: true, normalized_weight: 0.05 },
    { name: 'Year Built', value: 0.6, weight: 0.05, contribution: 0.03, available: true, normalized_weight: 0.05 },
    { name: 'Seismic Retrofit Status', value: 0.5, weight: 0.05, contribution: 0.025, available: true, normalized_weight: 0.05 },
  ];
}

test('nine factors with weights summing to exactly 1.00', () => {
  assert.equal(SVA_V3_FACTOR_ORDER.length, 9);
  assert.equal(Object.keys(SVA_V3_FACTOR_META).length, 9);
  assert.ok(Math.abs(SVA_V3_WEIGHT_TOTAL - 1.0) < 1e-12);
  const expectedWeights = [0.25, 0.15, 0.05, 0.15, 0.1, 0.15, 0.05, 0.05, 0.05];
  const actual = SVA_V3_FACTOR_ORDER.map((k) => SVA_V3_FACTOR_META[k].weight);
  assert.deepEqual(actual, expectedWeights);
});

test('scoringModelLabel renders the v3 nine-factor label', () => {
  assert.equal(scoringModelLabel({ scoring_version: 'v3' }), 'v3 (Nine-Factor Model)');
  assert.equal(scoringModelLabel({ scoring_version: 'v2' }), 'v2 (Five-Factor Model)');
  assert.equal(scoringModelLabel({}), 'legacy');
  assert.equal(scoringModelLabel(null), 'legacy');
});

test('buildFactorRows renders exactly nine rows in canonical order', () => {
  const rows = buildFactorRows(hypotheticalFactors());
  assert.equal(rows.length, 9);
  assert.deepEqual(rows.map((r) => r.key), SVA_V3_FACTOR_ORDER);
  assert.deepEqual(
    rows.map((r) => r.name),
    [
      'Crack Severity',
      'Element Criticality',
      'Material Baseline',
      'Structural System',
      'Site Conditions',
      'Structural Irregularities',
      'Number of Stories',
      'Year Built',
      'Seismic Retrofit Status',
    ],
  );
});

test('weighted contributions reconstruct the hypothetical SVA of 0.6850', () => {
  const rows = buildFactorRows(hypotheticalFactors());
  const totalContribution = rows.reduce((s, r) => s + r.contribution, 0);
  assert.ok(Math.abs(totalContribution - 0.685) < 1e-9);
  // Vulnerability index = adjusted SVA x 100.
  assert.ok(Math.abs(totalContribution * 100 - 68.5) < 1e-9);
});

test('contribution shares sum to 1.0 across available factors', () => {
  const rows = buildFactorRows(hypotheticalFactors());
  const shareTotal = rows.reduce((s, r) => s + r.share, 0);
  assert.ok(Math.abs(shareTotal - 1.0) < 1e-9);
});

test('individual subscores, weights and contributions map correctly', () => {
  const rows = buildFactorRows(hypotheticalFactors());
  const byKey = Object.fromEntries(rows.map((r) => [r.key, r]));
  assert.equal(byKey.crack_severity.value, 0.8);
  assert.equal(byKey.crack_severity.weight, 0.25);
  assert.ok(Math.abs(byKey.crack_severity.contribution - 0.2) < 1e-9);
  assert.equal(byKey.site_conditions.value, 0.65);
  assert.equal(byKey.structural_irregularities.value, 0.8);
  assert.equal(byKey.retrofit_status.value, 0.5);
});

test('unavailable factors render as unavailable with no contribution', () => {
  const factors = hypotheticalFactors();
  factors[1] = { name: 'Element Criticality', value: null, weight: 0.15, contribution: null, available: false, normalized_weight: null };
  const rows = buildFactorRows(factors);
  const element = rows.find((r) => r.key === 'element_criticality');
  assert.equal(element.available, false);
  assert.equal(element.value, null);
  assert.equal(element.contribution, null);
  assert.equal(element.share, 0);
  // Remaining contributions still sum to the reduced total (0.685 - 0.09).
  const total = rows.reduce((s, r) => s + (r.contribution || 0), 0);
  assert.ok(Math.abs(total - 0.595) < 1e-9);
});

test('historical v2 five-factor results render their five rows unchanged', () => {
  const v2 = [
    { name: 'Crack Severity', value: 0.5, weight: 0.35, contribution: 0.175 },
    { name: 'Element Criticality', value: 0.6, weight: 0.25, contribution: 0.15 },
    { name: 'Material Baseline', value: 0.54, weight: 0.15, contribution: 0.081 },
    { name: 'Number of Stories', value: 0.5, weight: 0.15, contribution: 0.075 },
    { name: 'Year Built', value: 0.8, weight: 0.1, contribution: 0.08 },
  ];
  const rows = buildFactorRows(v2);
  assert.equal(rows.length, 5);
  assert.ok(rows.every((r) => r.available));
});

test('formatting helpers handle numbers and unavailable values', () => {
  assert.equal(formatFactorNumber(0.8), '0.8000');
  assert.equal(formatFactorNumber(null), '—');
  assert.equal(formatFactorNumber(undefined), '—');
  assert.equal(formatCoverage({ coverage: 80 }), '80.00%');
  assert.equal(formatCoverage({ coverage: 100 }), '100.00%');
  assert.equal(formatCoverage({}), '100.00%');
});