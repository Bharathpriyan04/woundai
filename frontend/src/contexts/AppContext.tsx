import React, { createContext, useContext, useEffect, useState } from 'react';
import { api, getToken, setToken } from '../services/api';
import { Lang, TRANSLATIONS } from '../i18n/translations';

interface AppContextValue {
  user: any | null;
  loadingAuth: boolean;
  lang: Lang;
  setLang: (l: Lang) => void;
  t: (key: string) => string;
  highContrast: boolean;
  setHighContrast: (v: boolean) => void;
  largeText: boolean;
  setLargeText: (v: boolean) => void;
  reducedMotion: boolean;
  setReducedMotion: (v: boolean) => void;
  refreshUser: () => Promise<void>;
  loginWithToken: (token: string, user: any) => void;
  logout: () => void;
}

const AppContext = createContext<AppContextValue | null>(null);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<any | null>(null);
  const [loadingAuth, setLoadingAuth] = useState<boolean>(true);
  const [lang, setLangState] = useState<Lang>(() => (localStorage.getItem('woundai_lang') as Lang) || 'en');
  const [highContrast, setHighContrast] = useState(false);
  const [largeText, setLargeText] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  );

  const setLang = (l: Lang) => {
    setLangState(l);
    localStorage.setItem('woundai_lang', l);
  };

  const t = (key: string) => TRANSLATIONS[lang]?.[key] || TRANSLATIONS.en[key] || key;

  const refreshUser = async () => {
    if (!getToken()) {
      setUser(null);
      setLoadingAuth(false);
      return;
    }
    try {
      const me = await api.me();
      setUser(me);
    } catch {
      setToken(null);
      setUser(null);
    } finally {
      setLoadingAuth(false);
    }
  };

  useEffect(() => {
    refreshUser();
  }, []);

  useEffect(() => {
    document.body.classList.toggle('high-contrast', highContrast);
    document.documentElement.classList.toggle('large-text', largeText);
    document.documentElement.classList.toggle('reduced-motion', reducedMotion);
  }, [highContrast, largeText, reducedMotion]);

  const loginWithToken = (token: string, u: any) => {
    setToken(token);
    setUser(u);
  };

  const logout = () => {
    setToken(null);
    setUser(null);
  };

  return (
    <AppContext.Provider
      value={{
        user,
        loadingAuth,
        lang,
        setLang,
        t,
        highContrast,
        setHighContrast,
        largeText,
        setLargeText,
        reducedMotion,
        setReducedMotion,
        refreshUser,
        loginWithToken,
        logout,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside AppProvider');
  return ctx;
}
