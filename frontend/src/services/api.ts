// Backend origin comes from VITE_API_URL (set on Vercel to the Render
// backend URL). Unset = same-origin / Vite dev proxy; no hard-coded
// fallback host, so a missing env var fails visibly instead of silently
// calling a stale deployment.
const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');
export const API_PREFIX = `${API_BASE}/api/v1`;

// --- Day 6: SurgWound clinical fields (additive; all optional so legacy
// records created before Day 5, which lack them, keep rendering) ---
export type HeadStatus = 'confident' | 'uncertain' | 'low_reliability';
export type UrgencyLevel = 'green' | 'yellow' | 'red';
export type RetakeCode =
  | 'too_dark'
  | 'blurry'
  | 'glare'
  | 'too_far'
  | 'blank_or_obstructed';

export interface TopLabel {
  label: string;
  confidence: number;
}

export interface HeadResult {
  label: string;
  predicted_label?: string;
  confidence: number;
  calibrated?: boolean;
  abstained?: boolean;
  status?: HeadStatus | string;
  reliability?: string;
  top3?: TopLabel[];
  distribution?: Record<string, number>;
}

export interface UrgencyResult extends HeadResult {
  displayed_urgency?: UrgencyLevel | string;
  source?: 'model' | 'symptoms' | 'both' | string;
  guidance?: string;
}

export interface DifferentialEntry {
  condition: string;
  confidence: number;
  supporting?: string[];
}

export interface RetakeIssue {
  code: RetakeCode | string;
  message: string;
  severity: 'blocking' | 'warning' | string;
}

export interface AttributeResult {
  predicted: string;
  confidence: number;
  distribution?: Record<string, number>;
  status?: HeadStatus | string;
  abstained?: boolean;
  top3?: TopLabel[];
}

export interface WoundTypeResult extends HeadResult {
  source?: 'probe' | 'head' | string;
  model_version?: string;
  display_label?: string;
  low_reliability?: boolean;
  note?: string;
}

export interface RemediesEntry {
  key?: string;
  wound_type?: string;
  urgency?: string;
  mode?: string;
  gated_seek_care_only?: boolean;
  gate_reason?: string;
  food_habits?: string[];
  lifestyle?: string[];
  dos?: string[];
  donts?: string[];
  red_flags_same_day?: string[];
  red_flags_emergency?: string[];
  see_doctor?: string;
  disclaimer?: string;
  citation_ids?: string[];
  display_label?: { en?: string; ta?: string; hi?: string; review_required?: boolean };
}

export interface RemediesSnapshot {
  version?: string;
  content_status?: string;
  review_flag?: boolean;
  display_note?: string;
  condition_key?: string;
  requested_wound_type?: string | null;
  urgency_bucket?: string;
  gated_reason?: string | null;
  entry?: RemediesEntry;
}

export interface ClinicalFields {
  wound_type?: WoundTypeResult | null;
  remedies?: RemediesSnapshot | null;
  surgical_heads_applicable?: boolean;
  suppression_reason?: string | null;
  wound_type_status?: string;
  infection_risk?: HeadResult | null;
  urgency?: UrgencyResult | null;
  healing_status?: HeadResult | null;
  signs?: Record<string, HeadResult> | null;
  differential?: DifferentialEntry[] | null;
  plain_language_summary?: string | null;
  retake_issues?: RetakeIssue[];
  trained_on?: string;
  model_status?: string;
  model_version?: string;
  disclaimer?: string;
}

export interface WoundRecord extends ClinicalFields {
  [key: string]: any;
  attributes?: Record<string, AttributeResult> | null;
}

export interface QualityCheckResult {
  [key: string]: any;
  is_acceptable_for_inference?: boolean;
  quality_score?: number;
  retake_issues?: RetakeIssue[];
}

export function getToken(): string | null {
  return localStorage.getItem('woundai_token');
}

export function setToken(token: string | null) {
  if (token) localStorage.setItem('woundai_token', token);
  else localStorage.removeItem('woundai_token');
}

export function artifactUrl(relativePath: string | null | undefined): string {
  if (!relativePath) return '';
  const tok = getToken();
  const base = relativePath.startsWith('http') ? relativePath : `${API_BASE}${relativePath}`;
  return tok ? `${base}?token=${encodeURIComponent(tok)}` : base;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers: Record<string, string> = {
    ...((options.headers as Record<string, string>) || {}),
  };
  if (token) headers['Authorization'] = `Bearer ${token}`;
  if (!(options.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  const res = await fetch(`${API_PREFIX}${path}`, { ...options, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || err.message || msg;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => request<any>('/health'),
  datasets: () => request<any>('/datasets'),
  modelsInfo: () => request<any>('/models/info'),
  education: () => request<any>('/education'),

  register: (payload: { email: string; password: string; full_name: string; role?: string; preferred_language?: string }) =>
    request<any>('/auth/register', { method: 'POST', body: JSON.stringify(payload) }),
  login: (email: string, password: string) =>
    request<any>('/auth/login', { method: 'POST', body: JSON.stringify({ email, password }) }),
  resetPassword: (email: string, new_password: string) =>
    request<any>('/auth/password-reset', { method: 'POST', body: JSON.stringify({ email, new_password }) }),
  me: () => request<any>('/auth/me'),

  updatePatientProfile: (payload: any) =>
    request<any>('/profile/patient', { method: 'PUT', body: JSON.stringify(payload) }),
  updateDoctorProfile: (payload: any) =>
    request<any>('/profile/doctor', { method: 'PUT', body: JSON.stringify(payload) }),

  qualityCheck: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return request<QualityCheckResult>('/images/quality-check', { method: 'POST', body: fd });
  },
  analyzeImage: (
    file: File,
    photoDate: string,
    locationNote: string,
    consentConfirmed: boolean,
    symptomUrgency?: UrgencyLevel | '',
  ) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('photo_date', photoDate);
    fd.append('wound_location_note', locationNote);
    fd.append('consent_confirmed', String(consentConfirmed));
    // Symptom override (Day 5): backend displays max(model, symptoms);
    // symptoms can raise urgency, never lower it.
    if (symptomUrgency) fd.append('symptom_urgency', symptomUrgency);
    return request<WoundRecord>('/records/analyze', { method: 'POST', body: fd });
  },
  listRecords: () => request<WoundRecord[]>('/records'),
  getRecord: (id: number) => request<WoundRecord>(`/records/${id}`),
  deleteRecord: (id: number) => request<any>(`/records/${id}`, { method: 'DELETE' }),
  compareRecords: (record_a_id: number, record_b_id: number) =>
    request<any>('/records/compare', { method: 'POST', body: JSON.stringify({ record_a_id, record_b_id }) }),
  reviewRecord: (id: number, payload: { review_status: string; clinician_notes: string; flagged_for_attention: boolean }) =>
    request<any>(`/records/${id}/review`, { method: 'PUT', body: JSON.stringify(payload) }),

  submitQuestionnaire: (payload: any) =>
    request<any>('/questionnaires', { method: 'POST', body: JSON.stringify(payload) }),

  generateReport: (record_id: number, compared_record_id?: number) =>
    request<any>('/reports/generate', {
      method: 'POST',
      body: JSON.stringify({ record_id, compared_record_id: compared_record_id ?? null }),
    }),
  listReports: () => request<any[]>('/reports'),
  auditLogs: () => request<any[]>('/admin/audit-logs'),
};
