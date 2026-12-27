import React from 'react';
import { AlertTriangle, PhoneCall } from 'lucide-react';
import { useApp } from '../contexts/AppContext';

export const SafetyBanner: React.FC = () => {
  const { t } = useApp();
  return (
    <div
      role="region"
      aria-label="Medical safety disclaimer"
      className="border-b border-amber-300/60 bg-amber-50/85 px-4 py-2 text-xs text-amber-900/90 backdrop-blur-md"
    >
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
          <span>{t('emergencyBanner')}</span>
        </div>
        <div className="flex items-center gap-1.5 font-semibold text-amber-700">
          <PhoneCall className="h-3 w-3" />
          <span>Urgent symptoms → Contact local emergency services</span>
        </div>
      </div>
    </div>
  );
};
