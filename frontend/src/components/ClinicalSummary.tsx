import React from 'react';
import { AlertTriangle, Camera, HelpCircle, Info } from 'lucide-react';
import { useApp } from '../contexts/AppContext';
import type { ClinicalFields, HeadResult, RetakeIssue, WoundRecord } from '../services/api';

/**
 * Day 6 calm clinical layer: renders the additive SurgWound fields
 * (infection risk, urgency + symptom override, differential, signs,
 * retake guidance) wherever a record is shown. Every field is optional —
 * legacy records without them render nothing here instead of breaking.
 */

// Weak heads are never presented as confident, even if a payload says so.
export const WEAK_HEADS = new Set(['exudate', 'edema', 'closure', 'location']);

export function effectiveStatus(head: string, v?: HeadResult | null): string {
  if (!v) return 'uncertain';
  if (v.abstained || v.status === 'uncertain' || v.label === 'uncertain') return 'uncertain';
  if (WEAK_HEADS.has(head) || v.status === 'low_reliability') return 'low_reliability';
  return v.status || 'confident';
}

const pct = (c?: number) => `${Math.round((c ?? 0) * 100)}%`;
const pretty = (s?: string) => (s || '').replace(/_/g, ' ');

const RISK_STYLES: Record<string, string> = {
  low: 'border-emerald-400/40 bg-emerald-500/10 text-emerald-800',
  medium: 'border-amber-400/40 bg-amber-500/10 text-amber-800',
  high: 'border-rose-400/50 bg-rose-500/15 text-rose-800',
  uncertain: 'border-slate-400/40 bg-slate-500/10 text-slate-700',
};

const URGENCY_STYLES: Record<string, string> = {
  green: 'border-emerald-400/40 bg-emerald-500/10 text-emerald-800',
  yellow: 'border-amber-400/50 bg-amber-500/15 text-amber-800',
  red: 'border-rose-400/60 bg-rose-500/20 text-rose-900',
  uncertain: 'border-slate-400/40 bg-slate-500/10 text-slate-700',
};

const URGENCY_DOT: Record<string, string> = {
  green: 'bg-emerald-400',
  yellow: 'bg-amber-400',
  red: 'bg-rose-500',
  uncertain: 'bg-slate-400',
};

/** Compact chips for record tables (patient history, clinician queue). */
export const InfectionChip: React.FC<{ record: WoundRecord }> = ({ record }) => {
  const { t } = useApp();
  const r = record.infection_risk;
  if (!r) return <span className="text-slate-500">—</span>;
  const label = r.abstained ? 'uncertain' : r.label;
  const text =
    label === 'low' ? t('riskLow') : label === 'medium' ? t('riskMedium')
    : label === 'high' ? t('riskHigh') : t('uncertain');
  return (
    <span className={`badge-pill capitalize ${RISK_STYLES[label] || RISK_STYLES.uncertain}`}>
      {t('infectionRisk')}: {text}
      {!r.abstained && <span className="opacity-80">{pct(r.confidence)}</span>}
    </span>
  );
};

export const UrgencyChip: React.FC<{ record: WoundRecord }> = ({ record }) => {
  const { t } = useApp();
  const u = record.urgency;
  if (!u) return <span className="text-slate-500">—</span>;
  const level = u.displayed_urgency || u.label || 'uncertain';
  const text =
    level === 'green' ? t('urgencyGreen') : level === 'yellow' ? t('urgencyYellow')
    : level === 'red' ? t('urgencyRed') : t('uncertain');
  return (
    <span className={`badge-pill ${URGENCY_STYLES[level] || URGENCY_STYLES.uncertain}`}>
      <span aria-hidden className={`h-2 w-2 rounded-full ${URGENCY_DOT[level] || URGENCY_DOT.uncertain}`} />
      {text}
      {u.source === 'symptoms' && <span className="opacity-80">· {t('raisedBySymptoms')}</span>}
    </span>
  );
};

/** Structured retake guidance from quality-check / analyze responses. */
export const RetakeIssues: React.FC<{ issues?: RetakeIssue[] | null }> = ({ issues }) => {
  const { t } = useApp();
  if (!issues?.length) return null;
  return (
    <div className="space-y-1.5" role="group" aria-label={t('retakeTitle')}>
      <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-700">
        <Camera className="h-3.5 w-3.5" /> {t('retakeTitle')}
      </div>
      {issues.map((issue) => {
        const key = `retake_${issue.code}`;
        const translated = t(key);
        const message = translated !== key ? translated : issue.message;
        const blocking = issue.severity === 'blocking';
        return (
          <div
            key={issue.code}
            className={`flex items-start gap-2 rounded-lg border p-2.5 text-xs ${
              blocking
                ? 'border-rose-400/40 bg-rose-50 text-rose-900'
                : 'border-amber-400/35 bg-amber-50 text-amber-900'
            }`}
          >
            <AlertTriangle className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${blocking ? 'text-rose-600' : 'text-amber-600'}`} />
            <span>{message}</span>
          </div>
        );
      })}
    </div>
  );
};

const StatusBadge: React.FC<{ status: string }> = ({ status }) => {
  const { t } = useApp();
  if (status === 'low_reliability') {
    return (
      <span className="badge-pill border-amber-400/40 bg-amber-500/10 text-[10px] text-amber-700">
        {t('lowReliability')}
      </span>
    );
  }
  if (status === 'uncertain') {
    return (
      <span className="badge-pill border-slate-400/40 bg-slate-500/10 text-[10px] text-slate-600">
        {t('uncertain')}
      </span>
    );
  }
  return null;
};

interface Props {
  record: WoundRecord & ClinicalFields;
}

/**
 * Prominent infection-risk + urgency cards, differential top-3, signs with
 * reliability labelling, and retake guidance. Withheld entirely for legacy
 * records; for OOD records only the uncertain state is shown.
 */
export const ClinicalSummary: React.FC<Props> = ({ record }) => {
  const { t, lang } = useApp();
  const infection = record.infection_risk;
  const urgency = record.urgency;
  const differential = record.differential;
  const hasClinical = Boolean(infection || urgency || differential?.length);

  if (!hasClinical && !record.retake_issues?.length) return null;

  const level = urgency?.displayed_urgency || urgency?.label || 'uncertain';
  const urgencyUncertain = !urgency || (urgency.abstained && urgency.source === 'model');
  const infectionUncertain = !infection || infection.abstained || infection.label === 'uncertain';
  const guidanceKey =
    level === 'green' ? 'guidanceGreen' : level === 'yellow' ? 'guidanceYellow'
    : level === 'red' ? 'guidanceRed' : '';
  // Backend guidance is English; prefer the localised string when available.
  const guidance = guidanceKey ? t(guidanceKey) : urgency?.guidance;
  const riskText = infection
    ? infection.label === 'low' ? t('riskLow')
      : infection.label === 'medium' ? t('riskMedium')
      : infection.label === 'high' ? t('riskHigh') : t('uncertain')
    : t('uncertain');
  const urgencyText =
    level === 'green' ? t('urgencyGreen') : level === 'yellow' ? t('urgencyYellow')
    : level === 'red' ? t('urgencyRed') : t('uncertain');

  return (
    <section aria-label={t('infectionRisk')} className="mt-4 space-y-4">
      {record.is_ood ? (
        <div className="flex items-start gap-2 rounded-xl border border-amber-400/40 bg-amber-50 p-4 text-sm text-amber-900">
          <HelpCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
          <span>{t('couldNotAssess')}</span>
        </div>
      ) : (
        <>
          {/* Infection risk + urgency, prominent */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className={`rounded-xl border p-4 ${RISK_STYLES[infectionUncertain ? 'uncertain' : infection!.label] || RISK_STYLES.uncertain}`}>
              <div className="text-xs font-semibold uppercase tracking-wider opacity-80">
                {t('infectionRisk')}
              </div>
              {infectionUncertain ? (
                <p className="mt-1.5 flex items-start gap-2 text-sm">
                  <HelpCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{t('couldNotAssess')}</span>
                </p>
              ) : (
                <>
                  <div className="mt-1 font-display text-2xl font-bold capitalize">
                    {riskText}
                    <span className="ml-2 text-base font-semibold opacity-90">{pct(infection!.confidence)}</span>
                  </div>
                  <div className="text-[11px] opacity-75">
                    {infection!.calibrated ? t('calibratedConfidence') : ''}
                  </div>
                </>
              )}
            </div>

            <div className={`rounded-xl border p-4 ${URGENCY_STYLES[urgencyUncertain ? 'uncertain' : level] || URGENCY_STYLES.uncertain}`}>
              <div className="text-xs font-semibold uppercase tracking-wider opacity-80">
                {t('urgency')}
              </div>
              {urgencyUncertain ? (
                <p className="mt-1.5 flex items-start gap-2 text-sm">
                  <HelpCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{t('couldNotAssess')}</span>
                </p>
              ) : (
                <>
                  <div className="mt-1 flex flex-wrap items-center gap-2 font-display text-2xl font-bold">
                    <span aria-hidden className={`h-3 w-3 rounded-full ${URGENCY_DOT[level] || URGENCY_DOT.uncertain}`} />
                    {urgencyText}
                  </div>
                  {guidance && <p className="mt-1 text-sm opacity-90">{guidance}</p>}
                  {urgency?.source === 'symptoms' && (
                    <span className="badge-pill mt-2 border-slate-900/20 bg-white/70 text-[11px] font-semibold">
                      {t('raisedBySymptoms')}
                    </span>
                  )}
                  {urgency?.source === 'both' && (
                    <span className="badge-pill mt-2 border-slate-900/20 bg-white/70 text-[11px]">
                      {t('symptomsAgree')}
                    </span>
                  )}
                </>
              )}
            </div>
          </div>

          {lang === 'en' && record.plain_language_summary && (
            <p className="text-sm text-slate-700">{record.plain_language_summary}</p>
          )}

          {/* Differential top-3 */}
          {differential && differential.length > 0 && (
            <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-700">
                {t('differentialTitle')}
              </h3>
              <p className="mb-3 text-[11px] text-slate-500">{t('differentialNote')}</p>
              <div className="space-y-3">
                {differential.slice(0, 3).map((d) => (
                  <div key={d.condition}>
                    <div className="mb-1 flex items-baseline justify-between gap-3 text-xs">
                      <span className="text-slate-700">{d.condition}</span>
                      <span className="shrink-0 font-semibold text-slate-900">{pct(d.confidence)}</span>
                    </div>
                    <div
                      className="h-2 w-full overflow-hidden rounded-full bg-slate-200"
                      role="progressbar"
                      aria-label={d.condition}
                      aria-valuenow={Math.round(d.confidence * 100)}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-sky-400 to-violet-400"
                        style={{ width: pct(d.confidence) }}
                      />
                    </div>
                    {d.supporting && d.supporting.length > 0 && (
                      <details className="mt-1">
                        <summary className="cursor-pointer text-[11px] text-slate-500 hover:text-slate-700">
                          {t('supportingSigns')}
                        </summary>
                        <ul className="mt-1 list-disc pl-5 font-mono text-[11px] text-slate-500">
                          {d.supporting.map((s) => (
                            <li key={s}>{s}</li>
                          ))}
                        </ul>
                      </details>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Healing status + visual signs with reliability labelling */}
          {(record.healing_status || record.signs) && (
            <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-4">
              <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-violet-700">
                {t('signsTitle')}
              </h3>
              <div className="space-y-2">
                {record.healing_status && (
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="text-slate-600">{t('healingStatus')}</span>
                    <span className="flex items-center gap-2">
                      <span className="font-medium capitalize text-slate-900">
                        {effectiveStatus('healing_status', record.healing_status) === 'uncertain'
                          ? t('uncertain')
                          : `${pretty(record.healing_status.label)} (${pct(record.healing_status.confidence)})`}
                      </span>
                      <StatusBadge status={effectiveStatus('healing_status', record.healing_status)} />
                    </span>
                  </div>
                )}
                {record.signs &&
                  Object.entries(record.signs).map(([head, v]) => {
                    const status = effectiveStatus(head, v);
                    return (
                      <div key={head} className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="capitalize text-slate-600">{pretty(head)}</span>
                        <span className="flex items-center gap-2">
                          <span className={`capitalize ${status === 'confident' ? 'font-medium text-slate-900' : 'text-slate-600'}`}>
                            {status === 'uncertain' ? t('uncertain') : `${pretty(v.label)} (${pct(v.confidence)})`}
                          </span>
                          <StatusBadge status={status} />
                        </span>
                      </div>
                    );
                  })}
              </div>
            </div>
          )}
        </>
      )}

      <RetakeIssues issues={record.retake_issues} />

      {(record.trained_on || record.model_status) && (
        <p className="flex items-start gap-1.5 text-[11px] text-slate-500">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>
            {record.trained_on && <>{t('trainedOn')}: {record.trained_on}. </>}
            {record.model_version && <>{record.model_version}. </>}
            {t('disclaimerShort')}
          </span>
        </p>
      )}
    </section>
  );
};
