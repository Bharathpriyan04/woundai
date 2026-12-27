import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { KeyRound, Loader2, ShieldCheck, Stethoscope, User, UserCog } from 'lucide-react';
import { api } from '../services/api';
import { useApp } from '../contexts/AppContext';

export const AuthPage: React.FC = () => {
  const { loginWithToken } = useApp();
  const navigate = useNavigate();
  const [mode, setMode] = useState<'login' | 'register' | 'reset'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [role, setRole] = useState<'patient' | 'doctor'>('patient');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [info, setInfo] = useState('');

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    setInfo('');
    try {
      if (mode === 'login') {
        const res = await api.login(email, password);
        loginWithToken(res.access_token, res.user);
        navigate(res.user.role === 'doctor' || res.user.role === 'admin' ? '/doctor' : '/patient');
      } else if (mode === 'register') {
        const res = await api.register({ email, password, full_name: fullName, role });
        loginWithToken(res.access_token, res.user);
        navigate(role === 'doctor' ? '/doctor' : '/patient');
      } else {
        const res = await api.resetPassword(email, password);
        setInfo(res.message);
        setMode('login');
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const quickFillDemo = async (demoEmail: string, demoPass: string) => {
    setEmail(demoEmail);
    setPassword(demoPass);
    setLoading(true);
    setError('');
    try {
      const res = await api.login(demoEmail, demoPass);
      loginWithToken(res.access_token, res.user);
      navigate(res.user.role === 'doctor' || res.user.role === 'admin' ? '/doctor' : '/patient');
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-5xl px-6 py-16">
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-start">
        <div className="glass-panel p-7 lg:col-span-7">
          <div className="flex gap-2 mb-6">
            {(['login', 'register', 'reset'] as const).map((m) => (
              <button
                key={m}
                onClick={() => { setMode(m); setError(''); setInfo(''); }}
                className={`rounded-xl px-4 py-2 text-xs font-semibold uppercase tracking-wider transition ${
                  mode === m
                    ? 'bg-sky-400/20 text-sky-700 border border-sky-400/40'
                    : 'bg-white/60 text-slate-500 border border-transparent hover:text-slate-900'
                }`}
              >
                {m === 'reset' ? 'Reset Password' : m}
              </button>
            ))}
          </div>

          <h1 className="font-display text-2xl font-bold text-slate-900">
            {mode === 'login' ? 'Sign In to WoundAI' : mode === 'register' ? 'Create Monitoring Account' : 'Reset Account Password'}
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Protected with bcrypt password hashing, JWT sessions, and role-based access control.
          </p>

          <form onSubmit={submit} className="mt-6 space-y-4">
            {mode === 'register' && (
              <>
                <div>
                  <label className="text-xs font-medium text-slate-600">Full Name</label>
                  <input className="input-field mt-1" value={fullName} onChange={(e) => setFullName(e.target.value)} required placeholder="Enter full name" />
                </div>
                <div>
                  <label className="text-xs font-medium text-slate-600">Account Role</label>
                  <select className="input-field mt-1" value={role} onChange={(e) => setRole(e.target.value as any)}>
                    <option value="patient">Patient</option>
                    <option value="doctor">Healthcare Professional (Doctor)</option>
                  </select>
                </div>
              </>
            )}

            <div>
              <label className="text-xs font-medium text-slate-600">Email Address</label>
              <input className="input-field mt-1" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required placeholder="you@example.edu" />
            </div>

            <div>
              <label className="text-xs font-medium text-slate-600">
                {mode === 'reset' ? 'New Password (min 6 chars)' : 'Password'}
              </label>
              <input className="input-field mt-1" type="password" minLength={6} value={password} onChange={(e) => setPassword(e.target.value)} required placeholder="••••••••" />
            </div>

            {error && <div className="rounded-xl border border-rose-400/40 bg-rose-50 p-3 text-xs text-rose-800">{error}</div>}
            {info && <div className="rounded-xl border border-emerald-400/40 bg-emerald-50 p-3 text-xs text-emerald-800">{info}</div>}

            <button type="submit" disabled={loading} className="btn-primary w-full py-3">
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <KeyRound className="h-4 w-4" />}
              {mode === 'login' ? 'Sign In' : mode === 'register' ? 'Create Account' : 'Update Password'}
            </button>
          </form>
        </div>

        {/* Academic Evaluation Demo Accounts */}
        <div className="glass-panel p-6 lg:col-span-5 space-y-4">
          <div className="flex items-center gap-2 text-sky-700 text-xs font-semibold uppercase tracking-wider">
            <ShieldCheck className="h-4 w-4" /> Academic Evaluation Demo Access
          </div>
          <p className="text-xs text-slate-500 leading-relaxed">
            Use one of the isolated demo accounts below to test the patient dashboard, clinician review workflow, or admin audit logs using synthetic verification data. Never enter real patient details.
          </p>

          {[
            {
              label: 'Patient Demo Account',
              email: 'patient.demo@woundai.edu',
              pass: 'PatientDemo@2026',
              icon: User,
              desc: 'Includes 3 pre-analyzed synthetic longitudinal records.',
              accent: 'hover:border-cyan-400/50',
            },
            {
              label: 'Doctor Reviewer Demo',
              email: 'doctor.demo@woundai.edu',
              pass: 'DoctorDemo@2026',
              icon: Stethoscope,
              desc: 'Review records, add notes, flag warnings, export PDFs.',
              accent: 'hover:border-violet-400/50',
            },
            {
              label: 'Administrator Demo',
              email: 'admin.demo@woundai.edu',
              pass: 'AdminDemo@2026',
              icon: UserCog,
              desc: 'Full oversight + security audit log viewer.',
              accent: 'hover:border-amber-400/50',
            },
          ].map((acc) => (
            <button
              key={acc.email}
              disabled={loading}
              onClick={() => quickFillDemo(acc.email, acc.pass)}
              className={`w-full rounded-xl border border-slate-900/[0.08] bg-white/60 p-4 text-left transition ${acc.accent} hover:bg-white/80`}
            >
              <div className="flex items-center gap-2.5">
                <acc.icon className="h-4 w-4 text-sky-700" />
                <span className="text-sm font-semibold text-slate-900">{acc.label}</span>
              </div>
              <div className="mt-1 font-mono text-[11px] text-sky-700">{acc.email}</div>
              <div className="mt-1 text-[11px] text-slate-500">{acc.desc}</div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
