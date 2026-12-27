import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import {
  AlertTriangle,
  ClipboardList,
  Download,
  Eye,
  GitCompare,
  Loader2,
  PlusCircle,
  Stethoscope,
  Trash2,
} from 'lucide-react';
import { api, API_PREFIX, artifactUrl, getToken } from '../services/api';
import { useApp } from '../contexts/AppContext';
import { RecordDetailModal } from '../components/RecordDetailModal';
import { InfectionChip, UrgencyChip } from '../components/ClinicalSummary';

export const PatientDashboard: React.FC = () => {
  const { user, refreshUser } = useApp();
  const [records, setRecords] = useState<any[]>([]);
  const [reports, setReports] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<any>(null);

  // Comparison state
  const [cmpA, setCmpA] = useState<string>('');
  const [cmpB, setCmpB] = useState<string>('');
  const [cmpResult, setCmpResult] = useState<any>(null);
  const [comparing, setComparing] = useState(false);

  // Questionnaire state
  const [qForm, setQForm] = useState({
    discomfort_level: 1,
    changes_noticed: '',
    wound_location: '',
    redness_noticed: false,
    discharge_noticed: false,
    fever: false,
    increasing_pain: false,
    spreading_redness: false,
    increasing_swelling: false,
    pus_discharge: false,
    unpleasant_odour: false,
    wound_opening: false,
    significant_bleeding: false,
    feeling_unwell: false,
    doctor_reviewed_already: false,
    received_care_instructions: true,
  });
  const [qMsg, setQMsg] = useState('');
  const [qAlert, setQAlert] = useState(false);

  const loadData = async () => {
    setLoading(true);
    try {
      const [recs, reps] = await Promise.all([api.listRecords(), api.listReports()]);
      setRecords(recs);
      setReports(reps);
      if (recs.length >= 2) {
        setCmpA(String(recs[recs.length - 1].id));
        setCmpB(String(recs[0].id));
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (user) loadData();
    else setLoading(false);
  }, [user]);

  if (!user) {
    return (
      <div className="mx-auto max-w-2xl px-6 py-20 text-center space-y-4">
        <div className="glass-panel p-8 space-y-4">
          <h1 className="font-display text-2xl font-bold text-slate-900">Patient Dashboard</h1>
          <p className="text-sm text-slate-500">Please sign in (or click the Patient Demo Account) to view private monitoring records and reports.</p>
          <Link to="/auth" className="btn-primary">Sign In</Link>
        </div>
      </div>
    );
  }

  const chartData = [...records]
    .filter((r) => r.segmentation?.wound_area_percentage != null)
    .sort((a, b) => a.photo_date.localeCompare(b.photo_date))
    .map((r) => ({
      date: r.photo_date,
      areaPct: r.segmentation.wound_area_percentage,
      conf: Math.round((r.segmentation.segmentation_confidence || 0) * 100),
    }));

  const handleCompare = async () => {
    if (!cmpA || !cmpB) return;
    setComparing(true);
    try {
      const res = await api.compareRecords(Number(cmpA), Number(cmpB));
      setCmpResult(res);
    } finally {
      setComparing(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (!confirm('Delete this monitoring record and its private images?')) return;
    await api.deleteRecord(id);
    loadData();
  };

  const handleSubmitQ = async (e: React.FormEvent) => {
    e.preventDefault();
    const latestId = records[0]?.id;
    const res = await api.submitQuestionnaire({ ...qForm, record_id: latestId || null });
    setQMsg(res.safety_message);
    setQAlert(res.questionnaire.red_flag_triggered || res.questionnaire.urgent_flag_triggered);
    loadData();
  };

  const doc = user.patient_profile?.assigned_doctor;

  return (
    <div className="mx-auto max-w-7xl px-6 py-10 space-y-8">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-widest text-cyan-600">Patient Portal</span>
          <h1 className="mt-1 font-display text-3xl font-bold text-slate-900">{user.full_name}</h1>
          <div className="mt-1 flex flex-wrap gap-2 text-xs text-slate-500">
            <span className="badge-pill border-sky-400/30 bg-sky-500/10 text-sky-700 font-mono">
              ID: {user.patient_profile?.patient_code || 'N/A'}
            </span>
            <span>Records: {records.length}</span>
            <span>Reports: {reports.length}</span>
          </div>
        </div>
        <Link to="/analyze" className="btn-primary">
          <PlusCircle className="h-4 w-4" /> New Wound Analysis
        </Link>
      </div>

      {/* Longitudinal Area Chart + Doctor Card */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="glass-panel p-6 lg:col-span-8">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            Image-Based Area Trend (Uncalibrated)
          </h2>
          <p className="text-[11px] text-amber-800/80 mb-4">
            Tracks visible segmented % of frame across dated photos. Camera distance & angle affect pixel area — NOT a confirmed medical healing curve.
          </p>
          {chartData.length > 0 ? (
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData}>
                  <defs>
                    <linearGradient id="areaCyan" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.45} />
                      <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis dataKey="date" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} unit="%" />
                  <Tooltip
                    contentStyle={{ background: '#ffffff', color: '#1d1d1f', border: '1px solid rgba(56,189,248,0.3)', borderRadius: 12, fontSize: 12 }}
                  />
                  <Area type="monotone" dataKey="areaPct" name="Visible Area %" stroke="#38bdf8" strokeWidth={2.5} fill="url(#areaCyan)" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-12 text-center text-sm text-slate-500">Upload images to generate your timeline.</div>
          )}
        </div>

        <div className="glass-panel p-6 lg:col-span-4 space-y-3">
          <div className="flex items-center gap-2 text-violet-700 text-xs font-semibold uppercase tracking-wider">
            <Stethoscope className="h-4 w-4" /> Treating Clinician Info
          </div>
          {doc ? (
            <div className="space-y-1.5 text-sm">
              <div className="font-semibold text-slate-900">{doc.name}</div>
              <div className="text-xs text-slate-500">{doc.specialty}</div>
              <div className="text-xs text-slate-600">{doc.hospital_name}</div>
              <div className="text-xs text-sky-700">{doc.contact_email}</div>
              <div className="text-xs text-slate-500">{doc.contact_phone}</div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">No clinician assigned yet.</p>
          )}
          <div className="pt-3 border-t border-slate-900/[0.08]">
            <Link to="/education" className="text-xs font-medium text-cyan-700 hover:underline">
              View Recovery & Hygiene Education →
            </Link>
          </div>
        </div>
      </div>

      {/* Longitudinal Image Comparison */}
      {records.length >= 2 && (
        <div className="glass-panel p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="font-display text-lg font-semibold text-slate-900 flex items-center gap-2">
              <GitCompare className="h-5 w-5 text-violet-600" /> Siamese Longitudinal Image Comparison
            </h2>
            <div className="flex flex-wrap items-center gap-2">
              <select className="input-field !w-auto !py-1.5 !text-xs" value={cmpA} onChange={(e) => setCmpA(e.target.value)}>
                {records.map((r) => (
                  <option key={r.id} value={r.id}>{r.photo_date} ({r.record_uid.slice(0, 10)})</option>
                ))}
              </select>
              <span className="text-xs text-slate-500">vs</span>
              <select className="input-field !w-auto !py-1.5 !text-xs" value={cmpB} onChange={(e) => setCmpB(e.target.value)}>
                {records.map((r) => (
                  <option key={r.id} value={r.id}>{r.photo_date} ({r.record_uid.slice(0, 10)})</option>
                ))}
              </select>
              <button onClick={handleCompare} disabled={comparing} className="btn-primary !py-1.5 !text-xs">
                {comparing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : 'Compare'}
              </button>
            </div>
          </div>

          {cmpResult && (
            <div className="space-y-4 pt-2">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {[
                  { label: `Visit A (${cmpResult.record_a.photo_date})`, url: cmpResult.record_a.artifacts?.overlay_url },
                  { label: `Visit B (${cmpResult.record_b.photo_date})`, url: cmpResult.record_b.artifacts?.overlay_url },
                  { label: 'Visual Difference Map', url: cmpResult.diff_heatmap_url },
                ].map((im) => (
                  <div key={im.label} className="rounded-xl border border-slate-900/[0.08] bg-white/80 overflow-hidden">
                    <img src={artifactUrl(im.url)} alt={im.label} className="h-48 w-full object-contain bg-slate-100" />
                    <div className="py-2 text-center text-[11px] text-slate-600">{im.label}</div>
                  </div>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-3">
                  <div className="text-slate-500">Area A → B</div>
                  <div className="font-semibold text-slate-900 mt-0.5">{cmpResult.area_a_percentage}% → {cmpResult.area_b_percentage}%</div>
                </div>
                <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-3">
                  <div className="text-slate-500">Relative Area Change</div>
                  <div className="font-semibold text-cyan-700 mt-0.5">{cmpResult.relative_area_change_percent}%</div>
                </div>
                <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-3">
                  <div className="text-slate-500">Siamese Cosine Sim.</div>
                  <div className="font-semibold text-violet-700 mt-0.5">{cmpResult.siamese_cosine_similarity ?? 'N/A'}</div>
                </div>
                <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-3">
                  <div className="text-slate-500">Change Probability</div>
                  <div className="font-semibold text-amber-700 mt-0.5">
                    {cmpResult.siamese_change_probability != null ? `${Math.round(cmpResult.siamese_change_probability * 100)}%` : 'N/A'}
                  </div>
                </div>
              </div>
              <p className="text-[11px] text-slate-500">{cmpResult.interpretation_note}</p>
            </div>
          )}
        </div>
      )}

      {/* Monitoring History Table */}
      <div className="glass-panel p-6">
        <h2 className="font-display text-lg font-semibold text-slate-900 mb-4">Monitoring History</h2>
        {loading ? (
          <div className="py-8 text-center text-sm text-slate-500">Loading records…</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-900/[0.08] text-slate-500">
                  <th className="py-2.5 pr-4">Date</th>
                  <th className="py-2.5 pr-4">Record ID</th>
                  <th className="py-2.5 pr-4">Status</th>
                  <th className="py-2.5 pr-4">Risk / Urgency</th>
                  <th className="py-2.5 pr-4">Visible Area</th>
                  <th className="py-2.5 pr-4">Clinician Status</th>
                  <th className="py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {records.map((r) => (
                  <tr key={r.id} className="border-b border-slate-900/[0.05] hover:bg-white/60">
                    <td className="py-3 pr-4 text-slate-700">{r.photo_date}</td>
                    <td className="py-3 pr-4 font-mono text-sky-700">{r.record_uid}</td>
                    <td className="py-3 pr-4 capitalize">{r.analysis_status.replace('_', ' ')}</td>
                    <td className="py-3 pr-4">
                      <span className="flex flex-wrap gap-1.5">
                        <InfectionChip record={r} />
                        <UrgencyChip record={r} />
                      </span>
                    </td>
                    <td className="py-3 pr-4">{r.segmentation ? `${r.segmentation.wound_area_percentage}%` : '—'}</td>
                    <td className="py-3 pr-4 capitalize text-slate-600">{r.review_status.replace('_', ' ')}</td>
                    <td className="py-3 text-right flex justify-end gap-2">
                      <button onClick={() => setSelected(r)} className="btn-secondary !px-2.5 !py-1 !text-[11px]">
                        <Eye className="h-3.5 w-3.5" /> View
                      </button>
                      <button onClick={() => handleDelete(r.id)} className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-1.5 text-rose-700 hover:bg-rose-500/20" aria-label="Delete record">
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Symptom Questionnaire + Saved Reports */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <form onSubmit={handleSubmitQ} className="glass-panel p-6 lg:col-span-7 space-y-4">
          <div className="flex items-center gap-2 text-amber-700 text-xs font-semibold uppercase tracking-wider">
            <ClipboardList className="h-4 w-4" /> Self-Reported Symptom Check (Not a Diagnosis)
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="text-xs text-slate-600">Discomfort Level (0–10): {qForm.discomfort_level}</label>
              <input type="range" min={0} max={10} value={qForm.discomfort_level} onChange={(e) => setQForm({ ...qForm, discomfort_level: Number(e.target.value) })} className="w-full accent-sky-600 mt-1" />
            </div>
            <div>
              <label className="text-xs text-slate-600">Wound Location</label>
              <input className="input-field mt-1 !py-1.5 !text-xs" value={qForm.wound_location} onChange={(e) => setQForm({ ...qForm, wound_location: e.target.value })} placeholder="e.g., abdomen" />
            </div>
          </div>
          <div>
            <label className="text-xs text-slate-600">Changes noticed since last photo</label>
            <input className="input-field mt-1 !py-1.5 !text-xs" value={qForm.changes_noticed} onChange={(e) => setQForm({ ...qForm, changes_noticed: e.target.value })} placeholder="Optional observation for your doctor" />
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
            {[
              ['fever', 'Fever'],
              ['increasing_pain', 'Increasing pain'],
              ['spreading_redness', 'Spreading redness'],
              ['increasing_swelling', 'Increasing swelling'],
              ['pus_discharge', 'Pus-like discharge'],
              ['unpleasant_odour', 'Unpleasant odour'],
              ['wound_opening', 'Wound opening'],
              ['significant_bleeding', 'Significant bleeding'],
              ['feeling_unwell', 'Feeling unwell'],
            ].map(([key, label]) => (
              <label key={key} className="flex items-center gap-2 rounded-lg border border-slate-900/[0.08] bg-white/60 px-2.5 py-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={(qForm as any)[key]}
                  onChange={(e) => setQForm({ ...qForm, [key]: e.target.checked })}
                  className="accent-rose-400"
                />
                <span>{label}</span>
              </label>
            ))}
          </div>

          {qMsg && (
            <div className={`rounded-xl border p-3 text-xs flex items-start gap-2 ${qAlert ? 'border-rose-400/50 bg-rose-50 text-rose-900' : 'border-emerald-400/35 bg-emerald-50 text-emerald-800'}`}>
              {qAlert && <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600 mt-0.5" />}
              <span>{qMsg}</span>
            </div>
          )}

          <button type="submit" className="btn-primary !text-xs">Save Observations for Doctor</button>
        </form>

        <div className="glass-panel p-6 lg:col-span-5 space-y-3">
          <h2 className="font-display text-lg font-semibold text-slate-900">Downloadable PDF Reports</h2>
          {reports.length === 0 ? (
            <p className="text-xs text-slate-500">Open any record above and click “Download 5-Page PDF” to create a report.</p>
          ) : (
            <div className="space-y-2.5">
              {reports.map((rep) => (
                <div key={rep.id} className="flex items-center justify-between rounded-xl border border-slate-900/[0.08] bg-white/60 p-3 text-xs">
                  <div>
                    <div className="font-mono font-semibold text-sky-700">{rep.report_uid}</div>
                    <div className="text-[11px] text-slate-500">{new Date(rep.created_at).toLocaleString()}</div>
                  </div>
                  <a
                    href={`${API_PREFIX}/reports/${rep.id}/download?token=${encodeURIComponent(getToken() || '')}`}
                    target="_blank"
                    rel="noreferrer"
                    className="btn-secondary !px-2.5 !py-1 !text-[11px]"
                  >
                    <Download className="h-3.5 w-3.5" /> PDF
                  </a>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {selected && (
        <RecordDetailModal
          record={selected}
          onClose={() => setSelected(null)}
          onReportCreated={loadData}
        />
      )}
    </div>
  );
};
