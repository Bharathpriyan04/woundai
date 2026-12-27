import { describe, it, expect, beforeAll } from 'vitest';
import React from 'react';
import { renderToString } from 'react-dom/server';

let ClinicalSummary: any, RetakeIssues: any, AppProvider: any;
beforeAll(async () => {
  (globalThis as any).localStorage = { getItem: () => 'en', setItem: () => {}, removeItem: () => {} };
  ({ ClinicalSummary, RetakeIssues } = await import('./ClinicalSummary'));
  ({ AppProvider } = await import('../contexts/AppContext'));
});
const render = (el: React.ReactElement) => renderToString(<AppProvider>{el}</AppProvider>);

describe('ClinicalSummary', () => {
  it('legacy record renders nothing', () => {
    expect(render(<ClinicalSummary record={{ id: 1 }} />)).toBe('');
  });
  it('symptom override + differential + weak head labelling', () => {
    const html = render(<ClinicalSummary record={{
      infection_risk: { label: 'low', confidence: 0.8413, calibrated: true, abstained: false, status: 'confident' },
      urgency: { label: 'yellow', predicted_label: 'green', confidence: 0.9252, displayed_urgency: 'yellow', source: 'symptoms', guidance: 'Clinic visit within 48 hours.' },
      differential: [
        { condition: 'Normal inflammatory healing response', confidence: 0.6309, supporting: ['infection_risk low 0.84'] },
        { condition: 'Delayed healing / dehiscence risk', confidence: 0.2561, supporting: [] },
        { condition: 'Signs consistent with surgical site infection', confidence: 0.113, supporting: [] },
      ],
      healing_status: { label: 'healed', confidence: 0.8, status: 'confident' },
      signs: { exudate: { label: 'serous', confidence: 0.9, status: 'confident' }, erythema: { label: 'existent', confidence: 0.85, status: 'confident' } },
      plain_language_summary: 'Infection risk: low (84% calibrated confidence).',
      trained_on: 'SurgWound (480+69 images, CC-BY-SA 4.0)', model_version: 'surgwound-v1', model_status: 'loaded',
    }} />);
    expect(html).toContain('Raised by your symptoms');
    expect(html).toContain('84%');
    expect(html).toContain('Normal inflammatory healing response');
    expect(html).toContain('63%');
    expect(html).toContain('Low reliability'); // exudate downgraded despite status confident
  });
  it('abstained shows could-not-assess, not a confident label', () => {
    const html = render(<ClinicalSummary record={{
      infection_risk: { label: 'uncertain', confidence: 0.4, abstained: true, status: 'uncertain' },
      urgency: { label: 'uncertain', confidence: 0.42, abstained: true, displayed_urgency: 'green', source: 'model' },
    }} />);
    expect(html).toContain('Could not assess reliably');
    expect(html).not.toContain('Green — home care');
  });
  it('OOD withholds differential', () => {
    const html = render(<ClinicalSummary record={{ is_ood: true,
      infection_risk: { label: 'high', confidence: 0.9, status: 'confident' },
      differential: [{ condition: 'Signs consistent with surgical site infection', confidence: 0.9 }],
    }} />);
    expect(html).toContain('Could not assess reliably');
    expect(html).not.toContain('Signs consistent with');
  });
  it('non-surgical type suppresses surgical cards, shows remedies', () => {
    const html = render(<ClinicalSummary record={{
      wound_type: { label: 'diabetic_foot_ulcer', predicted_label: 'diabetic_foot_ulcer', confidence: 0.97, calibrated: true, abstained: false, status: 'confident', source: 'probe',
        top3: [{ label: 'diabetic_foot_ulcer', confidence: 0.97 }, { label: 'venous_leg_ulcer', confidence: 0.02 }] },
      surgical_heads_applicable: false, suppression_reason: 'non_surgical_type:diabetic_foot_ulcer',
      infection_risk: null, healing_status: null, signs: null, differential: [],
      urgency: { label: 'uncertain', confidence: 0.5, abstained: true, displayed_urgency: 'uncertain', source: 'model' },
      remedies: { version: '2026-12-27.1', content_status: 'draft_for_clinician_review', review_flag: true,
        condition_key: 'diabetic_foot_ulcer', urgency_bucket: 'unknown', gated_reason: null,
        entry: { gated_seek_care_only: false, food_habits: ['Protein at each meal'], lifestyle: ['Never walk barefoot'],
          dos: ['Check both feet daily'], donts: ['Do not walk barefoot'],
          red_flags_same_day: ['New sore'], red_flags_emergency: ['Spreading redness'],
          see_doctor: 'See your foot-care team.', disclaimer: 'Educational only.' } },
    }} />);
    expect(html).toContain('Diabetic foot ulcer');
    expect(html).toContain('97%');
    expect(html).toContain('do not apply to this wound type');
    expect(html).not.toContain('Infection Risk');
    expect(html).toContain('Protein at each meal');
    expect(html).toContain('Never walk barefoot');
    expect(html).toContain('Draft content pending clinician review');
  });
  it('abstained wound type + gated remedies seek-care only', () => {
    const html = render(<ClinicalSummary record={{
      wound_type: { label: 'uncertain', predicted_label: 'pressure_injury', confidence: 0.53, abstained: true, status: 'uncertain', source: 'probe',
        top3: [{ label: 'pressure_injury', confidence: 0.53 }] },
      surgical_heads_applicable: false,
      urgency: { label: 'uncertain', confidence: 0.5, abstained: true, displayed_urgency: 'uncertain', source: 'model' },
      remedies: { content_status: 'draft_for_clinician_review', review_flag: true, condition_key: 'uncertain',
        gated_reason: 'abstained',
        entry: { gated_seek_care_only: true, food_habits: [], lifestyle: [], dos: ['Seek care'],
          red_flags_same_day: ['Fever'], see_doctor: 'Contact your clinician promptly.', disclaimer: 'Educational only.' } },
    }} />);
    expect(html).toContain('could not be classified reliably');
    expect(html).toContain('Seek-care guidance only');
    expect(html).toContain('Contact your clinician promptly');
  });
  it('normal_no_wound labelled low reliability', () => {
    const html = render(<ClinicalSummary record={{
      wound_type: { label: 'normal_no_wound', predicted_label: 'normal_no_wound', confidence: 0.72,
        abstained: false, status: 'low_reliability', low_reliability: true, source: 'probe',
        top3: [{ label: 'normal_no_wound', confidence: 0.72 }] },
      surgical_heads_applicable: false,
      urgency: { label: 'uncertain', confidence: 0.5, abstained: true, displayed_urgency: 'uncertain', source: 'model' },
    }} />);
    expect(html).toContain('Normal / no wound seen');
    expect(html).toContain('Low reliability');
    expect(html).toContain('can be wrong');
  });
  it('retake issues localised by code', () => {
    const html = render(<RetakeIssues issues={[{ code: 'too_dark', message: 'x', severity: 'blocking' }, { code: 'blurry', message: 'y', severity: 'warning' }]} />);
    expect(html).toContain('Too dark');
    expect(html).toContain('Blurry');
  });
});
