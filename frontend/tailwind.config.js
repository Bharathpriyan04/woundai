/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        /* Phase 3 white-glass tokens (names kept so existing classes
           keep working; values are now light). */
        obsidian: '#F5F5F7',
        navy: '#EEF2F7',
        surface: '#FFFFFF',
        electric: '#0284C7',
        cyanGlow: '#0D9488',
        violetGlow: '#7C3AED',
        emeraldOk: '#059669',
      },
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', "'SF Pro Text'", 'system-ui', 'sans-serif'],
        display: ['Inter', '-apple-system', 'BlinkMacSystemFont', "'SF Pro Display'", 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        glow: '0 16px 40px rgba(37, 99, 235, 0.18)',
        glowPurple: '0 16px 40px rgba(124, 58, 237, 0.16)',
      },
      animation: {
        'pulse-slow': 'pulse 5s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        float: 'float 6s ease-in-out infinite',
      },
      keyframes: {
        float: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%': { transform: 'translateY(-10px)' },
        },
      },
    },
  },
  plugins: [],
};
