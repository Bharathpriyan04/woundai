import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  Activity,
  Accessibility,
  Globe,
  LogOut,
  Menu,
  Play,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { useApp } from '../contexts/AppContext';
import { Lang } from '../i18n/translations';

export const Navbar: React.FC = () => {
  const { user, logout, lang, setLang, t, highContrast, setHighContrast, largeText, setLargeText, reducedMotion, setReducedMotion } = useApp();
  const location = useLocation();
  const navigate = useNavigate();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [accessOpen, setAccessOpen] = useState(false);

  const navLinks = [
    { to: '/', label: t('navHome') },
    { to: '/analyze', label: t('navUpload') },
    { to: '/patient', label: t('navPatient') },
    { to: '/doctor', label: t('navDoctor') },
    { to: '/research', label: t('navResearch') },
    { to: '/education', label: t('navEducation') },
  ];

  /* Phase 3: reopen the scroll-scrub intro as an overlay over the
     current page (App.tsx listens; closing returns here untouched). */
  const watchIntro = () => {
    setMobileOpen(false);
    window.dispatchEvent(new Event('woundai:watch-intro'));
  };

  const handleLogout = () => {
    logout();
    navigate('/');
  };

  return (
    <header className="fixed top-0 left-0 right-0 z-50 border-b border-slate-900/[0.08] bg-white/70 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
        {/* Brand */}
        <Link to="/" className="flex items-center gap-2.5 group">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-teal-400 via-blue-500 to-violet-500 shadow-glow transition-transform group-hover:scale-105">
            <Activity className="h-5 w-5 text-white" strokeWidth={2.5} />
          </div>
          <div className="leading-tight">
            <span className="font-display text-lg font-bold tracking-tight text-slate-900">
              Wound<span className="text-sky-600">AI</span>
            </span>
            <span className="block text-[10px] font-medium uppercase tracking-widest text-slate-500">
              Research Prototype
            </span>
          </div>
        </Link>

        {/* Desktop Nav */}
        <nav className="hidden items-center gap-1 lg:flex" aria-label="Primary navigation">
          {navLinks.map((item) => {
            const active = location.pathname === item.to;
            return (
              <Link
                key={item.to}
                to={item.to}
                className={`rounded-full px-3.5 py-1.5 text-sm font-medium transition-all ${
                  active
                    ? 'bg-white text-slate-900 shadow-sm border border-slate-900/[0.08]'
                    : 'text-slate-600 hover:bg-white/60 hover:text-slate-900 border border-transparent'
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        {/* Controls */}
        <div className="flex items-center gap-2">
          {/* Watch Intro (Phase 3) — visible on every app page */}
          <button
            onClick={watchIntro}
            className="hidden md:inline-flex items-center gap-1.5 rounded-full border border-slate-900/[0.08] bg-white/60 px-3.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-white hover:text-slate-900"
          >
            <Play className="h-3.5 w-3.5 text-teal-600" />
            {t('introWatch')}
          </button>

          {/* Language switcher */}
          <div className="hidden sm:flex items-center gap-1 rounded-lg border border-slate-900/[0.08] bg-white/60 px-2 py-1">
            <Globe className="h-3.5 w-3.5 text-sky-600" />
            <select
              aria-label="Language"
              value={lang}
              onChange={(e) => setLang(e.target.value as Lang)}
              className="bg-transparent text-xs font-medium text-slate-700 focus:outline-none cursor-pointer"
            >
              <option value="en" className="bg-slate-100">EN</option>
              <option value="ta" className="bg-slate-100">தமிழ்</option>
              <option value="hi" className="bg-slate-100">हिंदी</option>
            </select>
          </div>

          {/* Accessibility popover */}
          <div className="relative">
            <button
              onClick={() => setAccessOpen(!accessOpen)}
              aria-label="Accessibility settings"
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-900/[0.08] bg-white/60 text-slate-700 hover:border-sky-400/40 hover:text-sky-700"
            >
              <Accessibility className="h-4 w-4" />
            </button>
            {accessOpen && (
              <div className="absolute right-0 mt-2 w-60 glass-panel p-4 space-y-3 z-50">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-sky-700">Accessibility</span>
                  <button onClick={() => setAccessOpen(false)} aria-label="Close accessibility menu">
                    <X className="h-3.5 w-3.5 text-slate-500" />
                  </button>
                </div>
                <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
                  <span>High Contrast</span>
                  <input type="checkbox" checked={highContrast} onChange={(e) => setHighContrast(e.target.checked)} className="accent-sky-600" />
                </label>
                <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
                  <span>Large Text</span>
                  <input type="checkbox" checked={largeText} onChange={(e) => setLargeText(e.target.checked)} className="accent-sky-600" />
                </label>
                <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
                  <span>Reduced Motion</span>
                  <input type="checkbox" checked={reducedMotion} onChange={(e) => setReducedMotion(e.target.checked)} className="accent-sky-600" />
                </label>
              </div>
            )}
          </div>

          {user ? (
            <div className="hidden sm:flex items-center gap-2">
              <div className="flex items-center gap-1.5 rounded-lg border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-1 text-xs text-emerald-800">
                <ShieldCheck className="h-3.5 w-3.5" />
                <span className="capitalize">{user.role}</span>
              </div>
              <button onClick={handleLogout} className="btn-secondary !px-3 !py-1.5 !text-xs">
                <LogOut className="h-3.5 w-3.5" />
                {t('signOut')}
              </button>
            </div>
          ) : (
            <div className="hidden sm:flex items-center gap-2">
              <Link to="/auth" className="btn-secondary !px-3.5 !py-1.5 !text-xs">
                {t('signIn')}
              </Link>
              <Link to="/analyze" className="btn-primary !px-3.5 !py-1.5 !text-xs">
                <Sparkles className="h-3.5 w-3.5" />
                {t('startAnalysis')}
              </Link>
            </div>
          )}

          <button
            className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-900/[0.08] bg-white/60 text-slate-700 lg:hidden"
            onClick={() => setMobileOpen(!mobileOpen)}
            aria-label="Toggle menu"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="border-t border-slate-900/[0.08] bg-white/90 px-4 pb-5 pt-3 lg:hidden space-y-2">
          {navLinks.map((item) => (
            <Link
              key={item.to}
              to={item.to}
              onClick={() => setMobileOpen(false)}
              className="block rounded-lg px-3 py-2 text-sm font-medium text-slate-700 hover:bg-white/60"
            >
              {item.label}
            </Link>
          ))}
          <button
            onClick={watchIntro}
            className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm font-medium text-slate-700 hover:bg-white/60"
          >
            <Play className="h-4 w-4 text-teal-600" />
            {t('introWatch')}
          </button>
          <div className="pt-2 flex gap-2">
            {user ? (
              <button onClick={() => { setMobileOpen(false); handleLogout(); }} className="btn-secondary w-full">
                {t('signOut')}
              </button>
            ) : (
              <Link to="/auth" onClick={() => setMobileOpen(false)} className="btn-primary w-full">
                {t('signIn')}
              </Link>
            )}
          </div>
        </div>
      )}
    </header>
  );
};
