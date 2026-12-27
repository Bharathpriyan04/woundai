import React, { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Loader2,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { api, type UrgencyLevel } from '../services/api';
import { useApp } from '../contexts/AppContext';
import { RecordDetailModal } from '../components/RecordDetailModal';
import { RetakeIssues } from '../components/ClinicalSummary';

export const AnalyzePage: React.FC = () => {
  const { user, t } = useApp();
  const fileRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [photoDate, setPhotoDate] = useState(() => new Date().toISOString().slice(0, 10));
  const [locationNote, setLocationNote] = useState('');
  const [consent, setConsent] = useState(false);
  // Symptom override: '' = not stated; otherwise sent as symptom_urgency and
  // the backend displays max(model, symptoms) — never lower than symptoms.
  const [symptomUrgency, setSymptomUrgency] = useState<UrgencyLevel | ''>('');

  const [quality, setQuality] = useState<any>(null);
  const [checking, setChecking] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState('');
  const [resultRecord, setResultRecord] = useState<any>(null);

  const handleFileSelected = async (f: File | null) => {
    if (!f) return;
    setError('');
    setQuality(null);
    setResultRecord(null);
    const okTypes = ['image/jpeg', 'image/png', 'image/webp'];
    if (!okTypes.includes(f.type) && !/\.(jpg|jpeg|png|webp)$/i.test(f.name)) {
      setError('Unsupported format. Please choose a JPG, JPEG, PNG, or WEBP image.');
      return;
    }
    if (f.size > 15 * 1024 * 1024) {
      setError('File exceeds the 15 MB size limit.');
      return;
    }
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));

    if (user) {
      setChecking(true);
      try {
        const q = await api.qualityCheck(f);
        setQuality(q);
      } catch (e: any) {
        setError(e.message);
      } finally {
        setChecking(false);
      }
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;
    if (!user) {
      setError('Please sign in (or click a demo login account) before uploading.');
      return;
    }
    if (!consent) {
      setError('Please confirm privacy consent before running image analysis.');
      return;
    }
    setAnalyzing(true);
    setProgress(22);
    setError('');
    const timer = setInterval(() => setProgress((p) => Math.min(88, p + 12)), 260);
    try {
      const rec = await api.analyzeImage(file, photoDate, locationNote, consent, symptomUrgency);
      setProgress(100);
      setResultRecord(rec);
    } catch (e: any) {
      setError(e.message);
    } finally {
      clearInterval(timer);
      setAnalyzing(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl px-6 py-10 space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-widest text-sky-600">
            Smart Capture & Inference
          </span>
          <h1 className="mt-1 font-display text-3xl font-bold text-slate-900 sm:text-4xl">
            {t('uploadTitle')}
          </h1>
          <p className="mt-2 max-w-2xl text-sm text-slate-500">
            Runs quality gating (blur, darkness, exposure, EXIF removal), Attention U-Net segmentation, Multi-Task attribute inference, Grad-CAM explainability, and Out-of-Distribution rejection.
          </p>
        </div>
        {!user && (
          <Link to="/auth" className="btn-primary">
            Sign In / Use Demo Account
          </Link>
        )}
      </div>

      {/* Photography Guidance */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {[
          'Sufficient, even indirect lighting',
          'Keep camera steady & focused',
          'Avoid excessive digital zoom',
          'Hold lens perpendicular to skin',
          'Exclude faces & personal IDs',
        ].map((tip, i) => (
          <div key={tip} className="glass-panel p-3.5 text-xs text-slate-600 flex items-center gap-2.5">
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-sky-500/15 text-sky-700 font-bold text-[11px]">
              {i + 1}
            </span>
            <span>{tip}</span>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Dropzone */}
        <div className="lg:col-span-7 space-y-4">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleFileSelected(e.dataTransfer.files?.[0] || null);
            }}
            onClick={() => fileRef.current?.click()}
            className="glass-panel group cursor-pointer border-2 border-dashed border-sky-400/35 p-8 text-center transition hover:border-sky-400/70 hover:bg-sky-500/[0.04]"
          >
            <input
              ref={fileRef}
              type="file"
              accept=".jpg,.jpeg,.png,.webp,image/*"
              capture="environment"
              className="hidden"
              onChange={(e) => handleFileSelected(e.target.files?.[0] || null)}
            />
            {previewUrl ? (
              <div className="space-y-3">
                <img
                  src={previewUrl}
                  alt="Selected wound preview"
                  className="mx-auto max-h-72 rounded-xl border border-slate-900/[0.08] object-contain"
                />
                <div className="text-xs text-slate-600">
                  {file?.name} ({((file?.size || 0) / 1024).toFixed(1)} KB) — Click to replace
                </div>
              </div>
            ) : (
              <div className="py-10 space-y-3">
                <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-sky-500/15 text-sky-700 group-hover:scale-105 transition">
                  <UploadCloud className="h-7 w-7" />
                </div>
                <div className="font-display text-lg font-semibold text-slate-900">
                  Drag & drop image or click to browse
                </div>
                <p className="text-xs text-slate-500">
                  JPG, JPEG, PNG, WEBP (max 15 MB) · Mobile rear camera supported
                </p>
              </div>
            )}
          </div>

          {/* Mobile Camera button */}
          <button
            onClick={() => fileRef.current?.click()}
            className="btn-secondary w-full"
          >
            <Camera className="h-4 w-4 text-sky-600" />
            Choose Image / Use Camera
          </button>
        </div>

        {/* Metadata, Quality Check & Submit */}
        <div className="lg:col-span-5 glass-panel p-6 space-y-4">
          <h2 className="font-display text-lg font-semibold text-slate-900 flex items-center gap-2">
            <ScanSearch className="h-5 w-5 text-sky-600" /> Pre-Check & Submission
          </h2>

          <div className="grid grid-cols-1 gap-3">
            <div>
              <label className="text-xs font-medium text-slate-600">Photograph Date</label>
              <input type="date" className="input-field mt-1" value={photoDate} onChange={(e) => setPhotoDate(e.target.value)} />
            </div>
            <div>
              <label className="text-xs font-medium text-slate-600">Approximate Location Note (optional)</label>
              <input
                type="text"
                className="input-field mt-1"
                placeholder="e.g., abdomen (synthetic test)"
                value={locationNote}
                onChange={(e) => setLocationNote(e.target.value)}
              />
            </div>
          </div>

          {/* Live Quality Report */}
          {checking && (
            <div className="flex items-center gap-2 text-xs text-sky-700">
              <Loader2 className="h-4 w-4 animate-spin" /> Checking blur, brightness, exposure & resolution…
            </div>
          )}
          {quality && (
            <div
              className={`rounded-xl border p-3.5 text-xs space-y-2 ${
                quality.is_acceptable_for_inference
                  ? 'border-emerald-400/35 bg-emerald-50 text-emerald-800'
                  : 'border-rose-400/40 bg-rose-50 text-rose-900'
              }`}
            >
              <div className="flex items-center justify-between font-semibold">
                <span className="flex items-center gap-1.5">
                  {quality.is_acceptable_for_inference ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 text-rose-600" />
                  )}
                  {quality.is_acceptable_for_inference ? 'Quality Gate Passed' : 'Quality Gate Flagged'}
                </span>
                <span>Score: {Math.round(quality.quality_score * 100)}%</span>
              </div>
              <div className="grid grid-cols-3 gap-2 text-[11px] opacity-90">
                <div>{quality.width}×{quality.height}px</div>
                <div>Blur: {quality.blur_score}</div>
                <div>Light: {quality.brightness_mean}</div>
              </div>
              {quality.rejection_reasons?.map((r: string) => (
                <div key={r} className="text-rose-700">• {r}</div>
              ))}
              {quality.warnings?.map((w: string) => (
                <div key={w} className="text-amber-700">• {w}</div>
              ))}
              <RetakeIssues issues={quality.retake_issues} />
            </div>
          )}

          {/* Symptom check — can raise urgency, never lower it */}
          <fieldset className="rounded-xl border border-slate-900/[0.08] bg-white/60 p-3">
            <legend className="px-1 text-xs font-medium text-slate-700">
              {t('symptomCheckTitle')}
            </legend>
            <p className="mb-2.5 text-[11px] text-amber-800/90">{t('symptomCheckHelp')}</p>
            <div className="space-y-2">
              {(
                [
                  ['', t('symptomSkip')],
                  ['green', t('symptomNone')],
                  ['yellow', t('symptomSome')],
                  ['red', t('symptomUrgent')],
                ] as [UrgencyLevel | '', string][]
              ).map(([value, label]) => (
                <label
                  key={value || 'skip'}
                  className={`flex cursor-pointer items-start gap-2.5 rounded-lg border px-2.5 py-2 text-xs transition ${
                    symptomUrgency === value
                      ? value === 'red'
                        ? 'border-rose-400/60 bg-rose-500/10 text-rose-900'
                        : value === 'yellow'
                          ? 'border-amber-400/50 bg-amber-500/10 text-amber-900'
                          : 'border-sky-400/50 bg-sky-500/10 text-sky-800'
                      : 'border-slate-900/[0.08] text-slate-600 hover:bg-white/80'
                  }`}
                >
                  <input
                    type="radio"
                    name="symptom-urgency"
                    value={value}
                    checked={symptomUrgency === value}
                    onChange={() => setSymptomUrgency(value)}
                    className="mt-0.5 accent-sky-600"
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </fieldset>

          {/* Consent */}
          <label className="flex items-start gap-2.5 rounded-xl border border-slate-900/[0.08] bg-white/60 p-3 text-xs text-slate-600 cursor-pointer">
            <input
              type="checkbox"
              checked={consent}
              onChange={(e) => setConsent(e.target.checked)}
              className="mt-0.5 accent-sky-600"
            />
            <span>{t('consentLabel')}</span>
          </label>

          {analyzing && (
            <div className="space-y-1.5">
              <div className="h-2 w-full rounded-full bg-slate-200 overflow-hidden">
                <div className="h-full bg-gradient-to-r from-sky-400 to-violet-400 transition-all duration-300" style={{ width: `${progress}%` }} />
              </div>
              <div className="text-[11px] text-sky-700">Running PyTorch segmentation, attribute CNN, OOD gate & Grad-CAM…</div>
            </div>
          )}

          {error && (
            <div className="rounded-xl border border-rose-400/40 bg-rose-50 p-3 text-xs text-rose-800">
              {error}
            </div>
          )}

          <button
            onClick={handleAnalyze}
            disabled={!file || analyzing || !user}
            className="btn-primary w-full py-3"
          >
            {analyzing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
            {t('runAnalysis')}
          </button>

          <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
            <span>Private storage · EXIF stripped · Auth-gated image routes</span>
          </div>
        </div>
      </div>

      {resultRecord && (
        <RecordDetailModal record={resultRecord} onClose={() => setResultRecord(null)} />
      )}
    </div>
  );
};
