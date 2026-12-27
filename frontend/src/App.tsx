import React, { Suspense, useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { AppProvider } from './contexts/AppContext';
import { Navbar } from './components/Navbar';
import { SafetyBanner } from './components/SafetyBanner';
import { LandingPage } from './pages/LandingPage';
import { AuthPage } from './pages/AuthPage';
import { AnalyzePage } from './pages/AnalyzePage';
import { PatientDashboard } from './dashboards/PatientDashboard';
import { DoctorDashboard } from './dashboards/DoctorDashboard';
import { ResearchPage } from './pages/ResearchPage';
import { EducationPage } from './pages/EducationPage';

/* Phase 3: "Watch Intro" in the navbar reopens the scroll-scrub intro as
   a full-screen overlay over whatever page is open. The page underneath
   stays mounted/preloaded, so Skip/Enter/Esc return to it exactly as it
   was. The intro chunk (with the embedded video) loads only on demand. */
const ScrollVideoIntro = React.lazy(
  () => import('./components/intro/ScrollVideoIntro')
);

export const WATCH_INTRO_EVENT = 'woundai:watch-intro';

const AppShell: React.FC = () => {
  const [introOpen, setIntroOpen] = useState(false);
  const closeIntro = useCallback(() => setIntroOpen(false), []);

  useEffect(() => {
    const open = () => setIntroOpen(true);
    window.addEventListener(WATCH_INTRO_EVENT, open);
    return () => window.removeEventListener(WATCH_INTRO_EVENT, open);
  }, []);

  useEffect(() => {
    if (!introOpen) return;
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = prev;
    };
  }, [introOpen]);

  return (
    <div className="min-h-screen flex flex-col bg-[#f5f5f7] text-slate-900">
      <Navbar />
      <div className="relative z-10 pt-[61px]">
        <SafetyBanner />
      </div>
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/auth" element={<AuthPage />} />
          <Route path="/analyze" element={<AnalyzePage />} />
          <Route path="/patient" element={<PatientDashboard />} />
          <Route path="/doctor" element={<DoctorDashboard />} />
          <Route path="/research" element={<ResearchPage />} />
          <Route path="/education" element={<EducationPage />} />
          <Route path="*" element={<LandingPage />} />
        </Routes>
      </main>
      {introOpen && (
        <div className="intro-overlay-scroll" role="dialog" aria-modal="true" aria-label="WoundAI intro">
          <Suspense fallback={null}>
            <ScrollVideoIntro variant="overlay" onEnter={closeIntro} onSkip={closeIntro} />
          </Suspense>
        </div>
      )}
    </div>
  );
};

export default function App() {
  return (
    <AppProvider>
      <BrowserRouter>
        <AppShell />
      </BrowserRouter>
    </AppProvider>
  );
}
