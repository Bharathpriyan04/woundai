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
  it('retake issues localised by code', () => {
    const html = render(<RetakeIssues issues={[{ code: 'too_dark', message: 'x', severity: 'blocking' }, { code: 'blurry', message: 'y', severity: 'warning' }]} />);
    expect(html).toContain('Too dark');
    expect(html).toContain('Blurry');
  });
});
