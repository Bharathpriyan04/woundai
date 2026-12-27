import React, { useState } from 'react';
import { AlertOctagon, Download, FileText, Info, Loader2, ShieldAlert, X } from 'lucide-react';
import { api, API_PREFIX, artifactUrl, getToken } from '../services/api';
import { ClinicalSummary, effectiveStatus } from './ClinicalSummary';
import { useApp } from '../contexts/AppContext';

interface Props {
  record: any;
  onClose: () => void;
  onReportCreated?: () => void;
}

export const RecordDetailModal: React.FC<Props> = ({ record, onClose, onReportCreated }) => {
  const { t } = useApp();
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState('');
  const [lastReport, setLastReport] = useState<any>(null);

  const handleGeneratePdf = async () => {
    setGenerating(true);
    setError('');
    try {
      const rep = await api.generateReport(record.id);
      setLastReport(rep);
      onReportCreated?.();
      const tok = getToken() || '';
      window.open(`${API_PREFIX}/reports/${rep.id}/download?token=${encodeURIComponent(tok)}`, '_blank');
    } catch (e: any) {
      setError(e.message);
    } finally {
      setGenerating(false);
    }
  };

  const statusColors: Record<string, string> = {
    analyzed: 'border-emerald-400/40 bg-emerald-500/10 text-emerald-700',
    uncertain: 'border-amber-400/40 bg-amber-500/10 text-amber-700',
    ood_rejected: 'border-rose-400/40 bg-rose-500/10 text-rose-700',
    quality_rejected: 'border-rose-400/40 bg-rose-500/10 text-rose-700',
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-100/40 p-4 backdrop-blur-sm">
      <div className="glass-panel relative max-h-[90vh] w-full max-w-5xl overflow-y-auto p-6">
        <button
          onClick={onClose}
          aria-label="Close detail modal"
          className="absolute right-4 top-4 rounded-lg border border-slate-900/[0.08] bg-white/60 p-2 text-slate-600 hover:bg-white/70"
        >
          <X className="h-4 w-4" />
        </button>

        <div className="flex flex-wrap items-center gap-3 pr-10">
          <h2 className="font-display text-2xl font-bold text-slate-900">{record.record_uid}</h2>
          <span className={`badge-pill capitalize ${statusColors[record.analysis_status] || 'border-slate-500/40 text-slate-700'}`}>
            {record.analysis_status.replace('_', ' ')}
          </span>
          <span className="badge-pill border-sky-400/30 bg-sky-500/10 text-sky-700">
            {record.photo_date}
          </span>
        </div>

        <p className="mt-2 text-sm text-slate-600">{record.status_message}</p>

        {record.is_synthetic_checkpoint && (
          <div className="mt-3 flex items-start gap-2 rounded-xl border border-indigo-400/30 bg-indigo-50 p-3 text-xs text-indigo-700">
            <Info className="h-4 w-4 shrink-0 text-indigo-700 mt-0.5" />
            <span>
              <strong>Verification Model Notice:</strong> This record was evaluated using the local PyTorch checkpoint trained on the synthetic tissue-patch benchmark (non-clinical). It validates end-to-end segmentation, Grad-CAM, and OOD safety logic—not clinical diagnosis.
            </span>
          </div>
        )}

        {record.is_ood && (
          <div className="mt-3 flex items-start gap-2 rounded-xl border border-rose-400/40 bg-rose-50 p-3 text-xs text-rose-800">
            <AlertOctagon className="h-4 w-4 shrink-0 text-rose-600 mt-0.5" />
            <span>
              <strong>Out-of-Distribution / Unsupported Image Gate Triggered:</strong> Model predictions were withheld safely instead of guessing a medical condition.
            </span>
          </div>
        )}

        {/* Day 6: infection risk, urgency, differential, signs, retake guidance.
            Renders nothing for legacy records without the additive fields. */}
        <ClinicalSummary record={record} />

        {/* 4-panel visual outputs */}
        <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[
            { label: 'Original (EXIF Stripped)', url: record.artifacts?.original_url },
            { label: 'Binary Mask (U-Net)', url: record.artifacts?.mask_url },
            { label: 'Segmentation Overlay', url: record.artifacts?.overlay_url },
            { label: 'Grad-CAM Heatmap (XAI)', url: record.artifacts?.gradcam_url },
          ].map((item) => (
            <div key={item.label} className="overflow-hidden rounded-xl border border-slate-900/[0.08] bg-white/80">
              <div className="aspect-square bg-slate-100 flex items-center justify-center">
                {item.url ? (
                  <img src={artifactUrl(item.url)} alt={item.label} className="h-full w-full object-contain" />
                ) : (
                  <span className="text-xs text-slate-500">Not generated</span>
                )}
              </div>
              <div className="px-2.5 py-2 text-center text-[11px] font-medium text-slate-600">
                {item.label}
              </div>
            </div>
          ))}
        </div>

        {/* Metrics & Attributes */}
        <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-700 mb-3">
              Segmentation Measurements
            </h3>
            {record.segmentation ? (
              <div className="grid grid-cols-2 gap-3 text-sm">
                <div>
                  <span className="text-xs text-slate-500">Visible Pixel Area</span>
                  <div className="font-semibold text-slate-900">{record.segmentation.wound_pixel_area?.toLocaleString()} px</div>
                </div>
                <div>
                  <span className="text-xs text-slate-500">Frame Area Ratio</span>
                  <div className="font-semibold text-cyan-700">{record.segmentation.wound_area_percentage}%</div>
                </div>
                <div>
                  <span className="text-xs text-slate-500">Seg. Confidence</span>
                  <div className="font-semibold text-emerald-700">{Math.round((record.segmentation.segmentation_confidence || 0) * 100)}%</div>
                </div>
                <div>
                  <span className="text-xs text-slate-500">Model Version</span>
                  <div className="font-mono text-xs text-slate-700">{record.model_version}</div>
                </div>
                <p className="col-span-2 text-[11px] text-amber-800/80">
                  * {record.segmentation.calibration_note}
                </p>
              </div>
            ) : (
              <p className="text-xs text-slate-500">No segmentation area reported for rejected/OOD image.</p>
            )}
          </div>

          <div className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-violet-700 mb-3">
              Supported Visual Attributes (Multi-Task CNN)
            </h3>
            {record.attributes ? (
              <div className="space-y-2.5">
                {Object.entries(record.attributes).map(([k, v]: [string, any]) => {
                  // Weak heads (exudate/edema/closure/location) are low-reliability
                  // assistive signs — never styled or labelled as confident.
                  const status = effectiveStatus(k, {
                    label: v.predicted,
                    confidence: v.confidence,
                    status: v.status,
                    abstained: v.abstained,
                  });
                  return (
                    <div key={k}>
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-1">
                        <span className="capitalize text-slate-600">{k.replace(/_/g, ' ')}</span>
                        <span className="flex items-center gap-2">
                          <span className={`capitalize ${status === 'confident' ? 'font-medium text-slate-900' : 'text-slate-600'}`}>
                            {status === 'uncertain'
                              ? t('uncertain')
                              : `${String(v.predicted).replace(/_/g, ' ')} (${Math.round(v.confidence * 100)}%)`}
                          </span>
                          {status === 'low_reliability' && (
                            <span className="badge-pill border-amber-400/40 bg-amber-500/10 text-[10px] text-amber-700">
                              {t('lowReliability')}
                            </span>
                          )}
                          {status === 'uncertain' && (
                            <span className="badge-pill border-slate-400/40 bg-slate-500/10 text-[10px] text-slate-600">
                              {t('uncertain')}
                            </span>
                          )}
                        </span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-slate-200 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            status === 'confident'
                              ? 'bg-gradient-to-r from-sky-400 to-violet-400'
                              : 'bg-slate-500/70'
                          }`}
                          style={{ width: `${Math.round(v.confidence * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-xs text-slate-500">Withheld safely due to OOD or insufficient image quality.</p>
            )}
          </div>
        </div>

        {/* Uncertainty warnings */}
        {record.uncertainty_warnings?.length > 0 && (
          <div className="mt-4 rounded-xl border border-amber-400/25 bg-amber-50 p-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-700 mb-1">
              <ShieldAlert className="h-3.5 w-3.5" /> Uncertainty & Limitations
            </div>
            <ul className="list-disc pl-5 text-xs text-amber-900/85 space-y-0.5">
              {record.uncertainty_warnings.map((w: string, i: number) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Clinician notes */}
        {record.clinician_notes && (
          <div className="mt-4 rounded-xl border border-emerald-400/25 bg-emerald-50 p-3 text-xs text-emerald-800">
            <strong className="text-emerald-700">Clinician Observation ({record.review_status.replace('_', ' ')}):</strong>{' '}
            {record.clinician_notes}
          </div>
        )}

        {/* PDF Actions */}
        <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-slate-900/[0.08] pt-4">
          <span className="text-xs text-slate-500">
            Includes full 5-page layout, comparison chart, symptom summary & mandatory medical disclaimer.
          </span>
          <div className="flex items-center gap-2">
            {error && <span className="text-xs text-rose-600">{error}</span>}
            {lastReport && (
              <span className="text-xs text-emerald-700 flex items-center gap-1">
                <FileText className="h-3.5 w-3.5" /> Generated {lastReport.report_uid}
              </span>
            )}
            <button onClick={handleGeneratePdf} disabled={generating} className="btn-primary">
              {generating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
              Download 5-Page PDF
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
