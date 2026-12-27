import React, { useEffect, useState } from 'react';
import { BookOpen, CheckCircle2, PhoneCall, ShieldAlert } from 'lucide-react';
import { api } from '../services/api';

export const EducationPage: React.FC = () => {
  const [data, setData] = useState<any>(null);

  useEffect(() => {
    api.education().then(setData).catch(() => {});
  }, []);

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 space-y-8">
      <div>
        <span className="text-xs font-semibold uppercase tracking-widest text-emerald-600">
          Safe Patient Knowledge Centre
        </span>
        <h1 className="mt-1 font-display text-3xl font-bold text-slate-900 sm:text-4xl">
          Recovery Awareness & Education
        </h1>
        <p className="mt-2 text-sm text-slate-500">
          General non-prescriptive information. Last reviewed: <span className="text-slate-700">{data?.last_reviewed || '2026-12-19'}</span>.
          This platform never prescribes medications, dosages, or personalized therapeutic diets.
        </p>
      </div>

      <div className="rounded-2xl border border-rose-400/35 bg-rose-50 p-5 flex items-start gap-3">
        <PhoneCall className="h-5 w-5 shrink-0 text-rose-600 mt-0.5" />
        <div className="text-sm text-rose-900">
          <strong>Emergency & Urgent Warning Signs:</strong> If you experience fever, rapidly spreading redness, worsening pain, pus-like discharge, unpleasant odour, wound edges opening, significant bleeding, or feeling unusually unwell, contact your treating doctor promptly or call local emergency services for severe symptoms.
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {(data?.sections || []).map((s: any) => (
          <div key={s.id} className="glass-panel p-6 space-y-3">
            <div className="flex items-center gap-2 text-sky-700">
              {s.id === 'warning_signs' ? <ShieldAlert className="h-5 w-5 text-rose-600" /> : <BookOpen className="h-5 w-5" />}
              <h2 className="font-display text-xl font-semibold text-slate-900">{s.title}</h2>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">{s.summary}</p>
            <ul className="space-y-2 text-xs text-slate-700">
              {s.points.map((pt: string) => (
                <li key={pt} className="flex items-start gap-2">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600 mt-0.5" />
                  <span>{pt}</span>
                </li>
              ))}
            </ul>
            <div className="pt-2 border-t border-slate-900/[0.08] text-[11px] text-slate-500">
              Source: {s.source}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
