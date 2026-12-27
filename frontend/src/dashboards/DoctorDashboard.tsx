import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Download,
  Shield,
  Stethoscope,
} from 'lucide-react';
import { api, API_PREFIX, artifactUrl, getToken } from '../services/api';
import { useApp } from '../contexts/AppContext';
import { ClinicalSummary, InfectionChip, UrgencyChip } from '../components/ClinicalSummary';

const REVIEW_STATUSES = [
  { value: 'pending_review', label: 'Pending Review' },
  { value: 'reviewed', label: 'Reviewed' },
  { value: 'follow_up_recommended', label: 'Follow-up Recommended' },
  { value: 'further_assessment_required', label: 'Further Assessment Required' },
  { value: 'closed_by_clinician', label: 'Closed by Clinician' },
];

export const DoctorDashboard: React.FC = () => {
  const { user } = useApp();
  const [records, setRecords] = useState<any[]>([]);
  const [auditLogs, setAuditLogs] = useState<any[]>([]);
  const [filterFlagged, setFilterFlagged] = useState(false);
  const [selected, setSelected] = useState<any>(null);
  const [statusVal, setStatusVal] = useState('reviewed');
  const [notesVal, setNotesVal] = useState('');
  const [flagVal, setFlagVal] = useState(false);
  const [savedMsg, setSavedMsg] = useState('');

  const isClinician = user && (user.role === 'doctor' || user.role === 'admin');

  const loadAll = async () => {
    const [recs, logs] = await Promise.all([api.listRecords(), api.auditLogs()]);
    setRecords(recs);
    setAuditLogs(logs);
    if (selected) {
      const updated = recs.find((r) => r.id === selected.id);
      if (updated) setSelected(updated);
    }
  };

  useEffect(() => {
    if (isClinician) loadAll();
  }, [user]);

  if (!isClinician) {
    return (
      <div className="mx-auto max-w-2xl px-6 py-20 text-center">
        <div className="glass-panel p-8 space-y-4">
          <Stethoscope className="h-10 w-10 text-violet-600 mx-auto" />
          <h1 className="font-display text-2xl font-bold text-slate-900">Clinician Review Portal</h1>
          <p className="text-sm text-slate-500">
            Role-restricted workspace for healthcare professionals and administrators. Sign in with the Doctor or Admin demo account to review records.
          </p>
          <Link to="/auth" className="btn-primary">Sign In as Clinician</Link>
        </div>
      </div>
    );
  }

  const pickRecord = (r: any) => {
    setSelected(r);
    setStatusVal(r.review_status);
    setNotesVal(r.clinician_notes || '');
    setFlagVal(Boolean(r.flagged_for_attention));
    setSavedMsg('');
  };

  const saveReview = async () => {
    if (!selected) return;
    await api.reviewRecord(selected.id, {
      review_status: statusVal,
      clinician_notes: notesVal,
      flagged_for_attention: flagVal,
    });
    setSavedMsg('Review status saved.');
    loadAll();
  };

  const exportPdf = async (recId: number) => {
    const rep = await api.generateReport(recId);
    window.open(`${API_PREFIX}/reports/${rep.id}/download?token=${encodeURIComponent(getToken() || '')}`, '_blank');
  };

  const isFlagged = (r: any) =>
    r.flagged_for_attention ||
    r.questionnaire?.red_flag_triggered ||
    r.urgency?.displayed_urgency === 'red' ||
    r.infection_risk?.label === 'high';
  const shown = filterFlagged ? records.filter(isFlagged) : records;

  return (
    <div className="mx-auto max-w-7xl px-6 py-10 space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-widest text-violet-600">Clinician Dashboard</span>
          <h1 className="mt-1 font-display text-3xl font-bold text-slate-900">{user.full_name}</h1>
          <p className="text-xs text-slate-500 mt-1">
            The system never auto-marks a patient medically cured. All review statuses require explicit clinician input.
          </p>
        </div>
        <label className="flex items-center gap-2 rounded-xl border border-amber-400/30 bg-amber-50 px-3.5 py-2 text-xs text-amber-800 cursor-pointer">
          <input type="checkbox" checked={filterFlagged} onChange={(e) => setFilterFlagged(e.target.checked)} className="accent-amber-400" />
          Show Flagged / Red-Flag Records Only
        </label>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {[
          { label: 'Total Records', val: records.length, color: 'text-sky-700' },
          { label: 'Pending Review', val: records.filter((r) => r.review_status === 'pending_review').length, color: 'text-amber-700' },
          { label: 'Flagged / Uncertainty', val: records.filter((r) => isFlagged(r) || r.is_ood).length, color: 'text-rose-700' },
          { label: 'Reviewed / Closed', val: records.filter((r) => r.review_status === 'reviewed' || r.review_status === 'closed_by_clinician').length, color: 'text-emerald-700' },
        ].map((k) => (
          <div key={k.label} className="glass-panel p-4">
            <div className="text-xs text-slate-500">{k.label}</div>
            <div className={`mt-1 font-display text-3xl font-bold ${k.color}`}>{k.val}</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Queue Table */}
        <div className="glass-panel p-5 lg:col-span-6 overflow-x-auto">
          <h2 className="font-display text-lg font-semibold text-slate-900 mb-3">Patient Monitoring Queue</h2>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-900/[0.08] text-slate-500">
                <th className="py-2 pr-3">Patient</th>
                <th className="py-2 pr-3">Date</th>
                <th className="py-2 pr-3">Area</th>
                <th className="py-2 pr-3">Risk / Urgency</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2">Flag</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr
                  key={r.id}
                  onClick={() => pickRecord(r)}
                  className={`cursor-pointer border-b border-slate-900/[0.05] transition ${selected?.id === r.id ? 'bg-sky-500/15' : 'hover:bg-white/80'}`}
                >
                  <td className="py-3 pr-3 font-medium text-slate-900">
                    <div>{r.patient_name || r.patient_code}</div>
                    <div className="font-mono text-[10px] text-sky-700">{r.record_uid}</div>
                  </td>
                  <td className="py-3 pr-3 text-slate-600">{r.photo_date}</td>
                  <td className="py-3 pr-3">{r.segmentation ? `${r.segmentation.wound_area_percentage}%` : 'OOD'}</td>
                  <td className="py-3 pr-3">
                    <span className="flex flex-wrap gap-1.5">
                      <InfectionChip record={r} />
                      <UrgencyChip record={r} />
                    </span>
                  </td>
                  <td className="py-3 pr-3 capitalize text-slate-600">{r.review_status.replace(/_/g, ' ')}</td>
                  <td className="py-3">
                    {isFlagged(r) && (
                      <AlertTriangle className="h-4 w-4 text-rose-600" />
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Review Inspector */}
        <div className="glass-panel p-5 lg:col-span-6 space-y-4">
          {selected ? (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-display text-lg font-semibold text-slate-900">{selected.record_uid}</h2>
                <button onClick={() => exportPdf(selected.id)} className="btn-secondary !py-1.5 !text-xs">
                  <Download className="h-3.5 w-3.5" /> Export PDF
                </button>
              </div>

              <div className="grid grid-cols-3 gap-2.5">
                {[
                  { label: 'Original', url: selected.artifacts?.original_url },
                  { label: 'Overlay', url: selected.artifacts?.overlay_url },
                  { label: 'Grad-CAM', url: selected.artifacts?.gradcam_url },
                ].map((im) => (
                  <div key={im.label} className="rounded-lg border border-slate-900/[0.08] bg-white/80 overflow-hidden">
                    <img src={artifactUrl(im.url)} alt={im.label} className="h-28 w-full object-contain bg-slate-100" />
                    <div className="py-1 text-center text-[10px] text-slate-500">{im.label}</div>
                  </div>
                ))}
              </div>

              {selected.questionnaire && (
                <div className={`rounded-xl border p-3 text-xs ${selected.questionnaire.red_flag_triggered ? 'border-rose-400/40 bg-rose-50 text-rose-900' : 'border-slate-900/[0.08] bg-white/60 text-slate-600'}`}>
                  <strong>Patient-Reported Symptoms:</strong> Discomfort {selected.questionnaire.discomfort_level}/10 · {selected.questionnaire.changes_noticed || 'No narrative'}
                  {selected.questionnaire.red_flag_triggered && <div className="mt-1 font-semibold text-rose-700">Red-flag symptom reported — prioritize direct clinical review.</div>}
                </div>
              )}

              {/* Day 6 clinical layer (nothing for legacy records) */}
              <ClinicalSummary record={selected} />

              <div className="space-y-3 pt-2 border-t border-slate-900/[0.08]">
                <div>
                  <label className="text-xs text-slate-600">Review Status</label>
                  <select className="input-field mt-1 !py-2" value={statusVal} onChange={(e) => setStatusVal(e.target.value)}>
                    {REVIEW_STATUSES.map((s) => (
                      <option key={s.value} value={s.value}>{s.label}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-slate-600">Clinician Observations</label>
                  <textarea className="input-field mt-1 min-h-[90px]" value={notesVal} onChange={(e) => setNotesVal(e.target.value)} placeholder="Enter clinical observations or follow-up recommendation…" />
                </div>
                <label className="flex items-center gap-2 text-xs text-slate-600 cursor-pointer">
                  <input type="checkbox" checked={flagVal} onChange={(e) => setFlagVal(e.target.checked)} className="accent-rose-400" />
                  Flag record for additional examination
                </label>

                <div className="flex items-center gap-3">
                  <button onClick={saveReview} className="btn-primary !py-2">
                    <ClipboardCheck className="h-4 w-4" /> Save Clinician Review
                  </button>
                  {savedMsg && <span className="text-xs text-emerald-700 flex items-center gap-1"><CheckCircle2 className="h-3.5 w-3.5" /> {savedMsg}</span>}
                </div>
              </div>
            </>
          ) : (
            <div className="py-20 text-center text-sm text-slate-500">
              Select a record from the monitoring queue to inspect overlays, Grad-CAM, and submit clinician notes.
            </div>
          )}
        </div>
      </div>

      {/* Audit Logs */}
      <div className="glass-panel p-5 overflow-x-auto">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-sky-700 mb-3">
          <Shield className="h-4 w-4" /> Security & Activity Audit Log
        </div>
        <table className="w-full text-left text-[11px]">
          <thead>
            <tr className="border-b border-slate-900/[0.08] text-slate-500">
              <th className="py-2 pr-3">Timestamp</th>
              <th className="py-2 pr-3">Action</th>
              <th className="py-2 pr-3">Resource</th>
              <th className="py-2">Details</th>
            </tr>
          </thead>
          <tbody>
            {auditLogs.slice(0, 15).map((l) => (
              <tr key={l.id} className="border-b border-slate-900/[0.05] text-slate-600">
                <td className="py-1.5 pr-3 text-slate-500">{new Date(l.created_at).toLocaleString()}</td>
                <td className="py-1.5 pr-3 font-mono text-sky-700">{l.action}</td>
                <td className="py-1.5 pr-3">{l.resource_type} {l.resource_id}</td>
                <td className="py-1.5 text-slate-500">{l.details}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
