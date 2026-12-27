import React, { Suspense } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useApp } from '../contexts/AppContext';

/* Phase 3: landing = scroll-scrub video intro (replaces the Phase 2 GSAP
   scenes Bharath found laggy). The intro + its embedded base64 video are
   lazy-loaded so clinical routes never pay for them; the dashboard pages
   are already in the main bundle, i.e. preloaded underneath the intro,
   so Enter has no load lag. Enter/Skip go to /analyze, the same CTA
   target the Phase 2 landing used. */
const ScrollVideoIntro = React.lazy(
  () => import('../components/intro/ScrollVideoIntro')
);

const LandingFallback: React.FC = () => {
  const { t } = useApp();
  return (
    <div
      style={{
        minHeight: '100svh',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        alignItems: 'center',
        textAlign: 'center',
        padding: '7.5rem 1.5rem 5.5rem',
        background:
          'radial-gradient(60% 50% at 15% 0%, rgba(45,212,191,0.20), transparent 60%), radial-gradient(55% 45% at 85% 8%, rgba(167,139,250,0.20), transparent 60%), #f5f5f7',
        color: '#1d1d1f',
        fontFamily: "Inter,-apple-system,'Segoe UI',system-ui,sans-serif",
      }}
    >
      <h1 style={{ fontSize: 'clamp(3.5rem,11vw,8rem)', fontWeight: 800, letterSpacing: '-0.04em', lineHeight: 1, margin: 0 }}>
        Wound<span style={{ color: '#2563eb' }}>AI</span>
      </h1>
      <p style={{ marginTop: '1.2rem', color: '#515154', maxWidth: '42.5rem', lineHeight: 1.55 }}>
        {t('introTagline')} {t('cineHeroSub')}
      </p>
      <Link
        to="/analyze"
        style={{
          marginTop: '2.5rem',
          background: '#1d1d1f',
          color: '#fff',
          textDecoration: 'none',
          fontWeight: 700,
          padding: '17px 38px',
          borderRadius: 999,
        }}
      >
        {t('introEnterDashboard')}
      </Link>
    </div>
  );
};

export const LandingPage: React.FC = () => {
  const navigate = useNavigate();
  const enter = () => navigate('/analyze');
  return (
    <Suspense fallback={<LandingFallback />}>
      <ScrollVideoIntro variant="page" onEnter={enter} onSkip={enter} />
    </Suspense>
  );
};
