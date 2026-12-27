import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { AlertCircle, Database, ExternalLink, FlaskConical } from 'lucide-react';
import { api } from '../services/api';

export const ResearchPage: React.FC = () => {
  const [modelsInfo, setModelsInfo] = useState<any>(null);
  const [dsData, setDsData] = useState<any>(null);

  useEffect(() => {
    api.modelsInfo().then(setModelsInfo).catch(() => {});
    api.datasets().then(setDsData).catch(() => {});
  }, []);

  const report = modelsInfo?.evaluation_report;
  const seg = report?.segmentation?.test_metrics;
  const attrMetrics = report?.attribute_analysis?.test_task_metrics || {};
  const barData = Object.entries(attrMetrics).map(([task, m]: [string, any]) => ({
    task: task.replace('_', ' '),
    accuracy: Math.round((m.accuracy || 0) * 100),
    macroF1: Math.round((m.macro_f1 || 0) * 100),
  }));

  const datasets = dsData?.registry?.datasets || [];
  const prep = dsData?.preprocessing_report;

  return (
    <div className="mx-auto max-w-7xl px-6 py-10 space-y-8">
      <div>
        <span className="text-xs font-semibold uppercase tracking-widest text-violet-600">
          Transparent Research & Evaluation
        </span>
        <h1 className="mt-1 font-display text-3xl font-bold text-slate-900 sm:text-4xl">
          Model Performance & Dataset Registry
        </h1>
        <p className="mt-2 max-w-3xl text-sm text-slate-500">
          All metrics shown below are read directly from <code className="text-sky-700">trained_models/evaluation_report.json</code> and <code className="text-sky-700">datasets/dataset_registry/registry.json</code>. Zero fabricated figures.
        </p>
      </div>

      {report?.is_synthetic_benchmark && (
        <div className="flex items-start gap-2.5 rounded-2xl border border-amber-400/35 bg-amber-50 p-4 text-xs text-amber-900">
          <AlertCircle className="h-4 w-4 shrink-0 text-amber-600 mt-0.5" />
          <div>
            <strong>Honest Benchmark Disclosure:</strong> {report.disclaimer}
          </div>
        </div>
      )}

      {/* Actual Model Metrics */}
      {seg && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
          {[
            { label: 'Seg. Dice (Test)', val: seg.dice.toFixed(4), c: 'text-sky-700' },
            { label: 'Seg. IoU (Test)', val: seg.iou.toFixed(4), c: 'text-cyan-700' },
            { label: 'Seg. Precision', val: seg.precision.toFixed(4), c: 'text-emerald-700' },
            { label: 'Seg. Recall', val: seg.recall.toFixed(4), c: 'text-violet-700' },
            {
              label: 'Siamese Change Acc.',
              val: report?.siamese_comparison?.test_change_detection_acc != null
                ? `${Math.round(report.siamese_comparison.test_change_detection_acc * 100)}%`
                : 'N/A',
              c: 'text-amber-700',
            },
          ].map((m) => (
            <div key={m.label} className="glass-panel p-4">
              <div className="text-xs text-slate-500">{m.label}</div>
              <div className={`mt-1 font-display text-2xl font-bold ${m.c}`}>{m.val}</div>
            </div>
          ))}
        </div>
      )}

      {/* Multi-Task Bar Chart + Preprocessing Audit */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="glass-panel p-6 lg:col-span-7">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-sky-700 mb-3">
            <FlaskConical className="h-4 w-4" /> Held-Out Test Split — Multi-Task Attribute CNN
          </div>
          {barData.length > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={barData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis dataKey="task" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} unit="%" domain={[0, 100]} />
                  <Tooltip contentStyle={{ background: '#ffffff', color: '#1d1d1f', border: '1px solid rgba(56,189,248,0.3)', borderRadius: 12, fontSize: 12 }} />
                  <Bar dataKey="accuracy" name="Accuracy %" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="macroF1" name="Macro F1 %" fill="#a78bfa" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-12 text-center text-sm text-slate-500">Evaluation report unavailable.</div>
          )}
        </div>

        <div className="glass-panel p-6 lg:col-span-5 space-y-3 text-xs">
          <h3 className="font-display text-lg font-semibold text-slate-900">Preprocessing & Leakage Audit</h3>
          {prep ? (
            <div className="space-y-2 text-slate-600">
              <div className="flex justify-between"><span>Original Images</span><strong className="text-slate-900">{prep.original_image_count}</strong></div>
              <div className="flex justify-between"><span>Valid Images</span><strong className="text-emerald-700">{prep.valid_image_count}</strong></div>
              <div className="flex justify-between"><span>Rejected / Corrupted</span><strong>{prep.rejected_image_count}</strong></div>
              <div className="flex justify-between"><span>Difficult-but-Valid Flagged</span><strong>{prep.difficult_but_valid_count}</strong></div>
              <div className="flex justify-between"><span>Exact Duplicates</span><strong>{prep.exact_duplicate_count}</strong></div>
              <div className="flex justify-between"><span>Near Duplicates (Longitudinal)</span><strong>{prep.near_duplicate_count}</strong></div>
              <div className="flex justify-between"><span>Patient-Grouped Split</span><strong className="text-sky-700">{prep.split_distribution?.train} / {prep.split_distribution?.validation} / {prep.split_distribution?.test}</strong></div>
              <div className="flex justify-between"><span>Zero Patient Leakage Check</span><strong className="text-emerald-700">{prep.leakage_check_passed ? 'PASSED' : 'FAILED'}</strong></div>
              <div className="flex justify-between"><span>OOD Test Samples</span><strong>{prep.ood_verification_count}</strong></div>
            </div>
          ) : (
            <p className="text-slate-500">Run preprocessing pipeline to populate audit stats.</p>
          )}
        </div>
      </div>

      {/* Dataset Registry Table */}
      <div className="glass-panel p-6 overflow-x-auto">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-700 mb-4">
          <Database className="h-4 w-4" /> Master Multi-Dataset Registry
        </div>
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-900/[0.08] text-slate-500">
              <th className="py-2.5 pr-4">Dataset</th>
              <th className="py-2.5 pr-4">Category</th>
              <th className="py-2.5 pr-4">Images</th>
              <th className="py-2.5 pr-4">Masks</th>
              <th className="py-2.5 pr-4">License</th>
              <th className="py-2.5 pr-4">Access Status</th>
              <th className="py-2.5">Source</th>
            </tr>
          </thead>
          <tbody>
            {datasets.map((d: any) => (
              <tr key={d.id} className="border-b border-slate-900/[0.05] hover:bg-white/60">
                <td className="py-3 pr-4 font-semibold text-slate-900">{d.name}</td>
                <td className="py-3 pr-4 text-slate-600">{d.wound_category}</td>
                <td className="py-3 pr-4">{d.image_count ?? 'Verify'}</td>
                <td className="py-3 pr-4">{d.segmentation_masks ? 'Yes' : 'No'}</td>
                <td className="py-3 pr-4 text-slate-600">{d.license}</td>
                <td className="py-3 pr-4">
                  <span className="badge-pill border-slate-900/10 bg-white/60 text-[10px] text-slate-700">
                    {d.access_status}
                  </span>
                </td>
                <td className="py-3">
                  {d.source_url?.startsWith('http') ? (
                    <a href={d.source_url} target="_blank" rel="noreferrer" className="text-sky-700 hover:underline inline-flex items-center gap-1">
                      Link <ExternalLink className="h-3 w-3" />
                    </a>
                  ) : (
                    <span className="text-slate-500">Local</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
