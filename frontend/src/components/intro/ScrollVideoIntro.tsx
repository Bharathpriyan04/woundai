import React, { useEffect, useRef, useState } from 'react';
import { useApp } from '../../contexts/AppContext';
import { INTRO_POSTER_SRC, INTRO_VIDEO_SRC } from './introVideoData';
import './intro.css';

/* Phase 3 — scroll-scrub video intro (replaces the laggy GSAP scenes).
   Tuning knobs (change one at a time from Bharath's feel report):
   - TRACK_VH: scroll length for the whole 15s clip. Longer = slower.
     1000vh is the OMNI-proven starting point for a slow cinematic feel.
   - LERP_RATE: smoothing strength; displayed time eases toward the
     scroll target with factor min(1, dt * LERP_RATE). Higher = snappier,
     lower = floatier. 4.5 matches the OMNI intro. */
const TRACK_VH = 1000;
const LERP_RATE = 4.5;

/* Chapter caption windows in video-progress terms (0..1), timed to the
   clip: capture -> phone analysis -> healing timeline -> doctor report
   -> white end card. */
const CHAPTERS = [
  { from: 0.015, to: 0.3, eyebrow: 'cineCaptureEyebrow', title1: 'cineCaptureTitle1', title2: 'cineCaptureTitle2', sub: 'cineCaptureSub' },
  { from: 0.33, to: 0.53, eyebrow: 'cineAnalysisEyebrow', title1: 'cineAnalysisTitle1', title2: 'cineAnalysisTitle2', sub: 'cineAnalysisSub' },
  { from: 0.56, to: 0.7, eyebrow: 'cineTimelineEyebrow', title1: 'cineTimelineTitle1', title2: 'cineTimelineTitle2', sub: 'cineTimelineSub' },
  { from: 0.73, to: 0.9, eyebrow: 'cineReportEyebrow', title1: 'cineReportTitle1', title2: 'cineReportTitle2', sub: 'cineReportSub' },
] as const;

const END_FROM = 0.925;

function captionOpacity(progress: number, from: number, to: number): number {
  const fade = 0.035;
  if (progress < from || progress > to) return 0;
  if (progress < from + fade) return (progress - from) / fade;
  if (progress > to - fade) return Math.max(0, (to - progress) / fade);
  return 1;
}

interface Props {
  /** 'page' = landing route (window scroll). 'overlay' = Watch Intro
      reopened over a dashboard page (own scroll container, closing
      returns to the page underneath untouched). */
  variant: 'page' | 'overlay';
  onEnter: () => void;
  onSkip: () => void;
}

export const ScrollVideoIntro: React.FC<Props> = ({ variant, onEnter, onSkip }) => {
  const { t, reducedMotion } = useApp();
  const trackRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const barRef = useRef<HTMLDivElement | null>(null);
  const [progress, setProgress] = useState(0);
  const [videoFailed, setVideoFailed] = useState(false);
  const [isMobile, setIsMobile] = useState(
    () => typeof window !== 'undefined' && window.matchMedia('(max-width: 767px)').matches
  );

  useEffect(() => {
    const mq = window.matchMedia('(max-width: 767px)');
    const onChange = () => setIsMobile(mq.matches);
    mq.addEventListener?.('change', onChange);
    return () => mq.removeEventListener?.('change', onChange);
  }, []);

  const staticMode = reducedMotion || isMobile || videoFailed;

  /* Esc skips the intro from anywhere in it. */
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onSkip();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onSkip]);

  /* Scroll -> video time with lerp smoothing. One rAF loop; React state
     only updates in ~0.4% progress steps (captions/end overlay), the
     progress bar is driven by ref so scrolling never re-renders. */
  useEffect(() => {
    if (staticMode) return;
    let raf = 0;
    let last = performance.now();
    let displayed = 0;
    let lastStateProgress = -1;

    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const track = trackRef.current;
      const video = videoRef.current;
      if (track) {
        const rect = track.getBoundingClientRect();
        const scrollable = Math.max(1, rect.height - window.innerHeight);
        const p = Math.min(1, Math.max(0, -rect.top / scrollable));
        if (barRef.current) barRef.current.style.transform = `scaleX(${p})`;
        if (Math.abs(p - lastStateProgress) > 0.004 || p === 0 || p === 1) {
          lastStateProgress = p;
          setProgress(p);
        }
        if (video && Number.isFinite(video.duration) && video.duration > 0) {
          const target = p * Math.max(0, video.duration - 0.05);
          displayed += (target - displayed) * Math.min(1, dt * LERP_RATE);
          if (Math.abs(target - displayed) < 0.01) displayed = target;
          if (!video.seeking && Math.abs(video.currentTime - displayed) > 0.015) {
            try {
              video.currentTime = displayed;
            } catch {
              /* seeking can throw before metadata loads; next frame retries */
            }
          }
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [staticMode]);

  const replay = () => {
    const track = trackRef.current;
    if (!track) return;
    if (variant === 'overlay') {
      track.closest('.intro-overlay-scroll')?.scrollTo({ top: 0, behavior: 'smooth' });
    } else {
      window.scrollTo({ top: track.getBoundingClientRect().top + window.scrollY, behavior: 'smooth' });
    }
  };

  if (staticMode) {
    return (
      <div className="intro-root">
        <div className="intro-static">
          <p className="intro-eyebrow">{t('cineHeroEyebrow')}</p>
          <h1>
            Wound<span>AI</span>
          </h1>
          <p className="intro-tagline">{t('introTagline')}</p>
          <p className="intro-end-sub">{t('cineHeroSub')}</p>
          <div className="intro-actions">
            <button type="button" className="intro-btn intro-btn-primary" onClick={onEnter}>
              {t('introEnterDashboard')}
            </button>
            {variant === 'overlay' && (
              <button type="button" className="intro-btn intro-btn-ghost" onClick={onSkip}>
                {t('introSkip')}
              </button>
            )}
          </div>
          <img src={INTRO_POSTER_SRC} alt="" aria-hidden="true" />
          <div className="intro-chapters">
            {CHAPTERS.map((c) => (
              <section key={c.eyebrow}>
                <p className="intro-eyebrow">{t(c.eyebrow)}</p>
                <h2>
                  {t(c.title1)} {t(c.title2)}
                </h2>
                <p>{t(c.sub)}</p>
              </section>
            ))}
          </div>
          <p className="intro-disclaimer">{t('cineFooter')}</p>
        </div>
      </div>
    );
  }

  const endOpacity = Math.min(1, Math.max(0, (progress - END_FROM) / 0.045));
  const showEnd = endOpacity > 0;

  return (
    <div className="intro-root">
      <div ref={trackRef} className="intro-track" style={{ height: `${TRACK_VH}vh` }}>
        <div className={variant === 'page' ? 'intro-stage intro-stage-page' : 'intro-stage'}>
          <video
            ref={videoRef}
            className="intro-video"
            src={INTRO_VIDEO_SRC}
            poster={INTRO_POSTER_SRC}
            muted
            playsInline
            preload="auto"
            aria-hidden="true"
            onError={() => setVideoFailed(true)}
          />
          <div className="intro-veil" aria-hidden="true" />

          {CHAPTERS.map((c) => {
            const opacity = captionOpacity(progress, c.from, c.to);
            if (opacity <= 0) return null;
            return (
              <div
                key={c.eyebrow}
                className="intro-caption"
                style={{ opacity, transform: `translateY(${(1 - opacity) * 18}px)` }}
                aria-hidden={opacity < 0.6}
              >
                <p className="intro-eyebrow">{t(c.eyebrow)}</p>
                <h2>
                  {t(c.title1)}
                  <br />
                  {t(c.title2)}
                </h2>
                <p>{t(c.sub)}</p>
              </div>
            );
          })}

          {showEnd && (
            <div className="intro-end" style={{ opacity: endOpacity }} aria-hidden={endOpacity < 0.6}>
              <h1>
                Wound<span>AI</span>
              </h1>
              <p className="intro-tagline">{t('introTagline')}</p>
              <p className="intro-end-sub">{t('cineTrustSub')}</p>
              <div className="intro-actions">
                <button
                  type="button"
                  className="intro-btn intro-btn-primary"
                  onClick={onEnter}
                  tabIndex={endOpacity < 0.6 ? -1 : 0}
                >
                  {t('introEnterDashboard')}
                </button>
                <button
                  type="button"
                  className="intro-btn intro-btn-ghost"
                  onClick={replay}
                  tabIndex={endOpacity < 0.6 ? -1 : 0}
                >
                  {t('introReplay')}
                </button>
              </div>
              <p className="intro-disclaimer">{t('cineFooter')}</p>
            </div>
          )}

          <button type="button" className="intro-skip" onClick={onSkip}>
            {t('introSkip')}
          </button>

          {progress < 0.02 && (
            <div className="intro-hint" aria-hidden="true">
              <span>{t('introScrollToPlay')}</span>
              <span className="intro-hint-line" />
            </div>
          )}

          <div className="intro-progress" aria-hidden="true">
            <div ref={barRef} style={{ transform: 'scaleX(0)' }} />
          </div>
        </div>
      </div>
    </div>
  );
};

export default ScrollVideoIntro;
