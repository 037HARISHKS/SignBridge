import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { DEFAULT_PREFERENCES, api, type Preferences } from '../services/api';
import { useAuth } from './AuthContext';

interface PrefsState {
  prefs: Preferences;
  loaded: boolean;
  update(patch: Partial<Preferences>): Promise<void>;
  error: string | null;
}

const PrefsContext = createContext<PrefsState | null>(null);

function applyTheme(theme: Preferences['theme']) {
  localStorage.setItem('sb-theme', theme);
  const dark = theme === 'dark' || (theme === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.classList.toggle('dark', dark);
}

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  const [prefs, setPrefs] = useState<Preferences>(() => ({
    ...DEFAULT_PREFERENCES,
    theme: (localStorage.getItem('sb-theme') as Preferences['theme']) || 'system',
  }));
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!user) {
      setLoaded(false);
      return;
    }
    let cancelled = false;
    api
      .get<Preferences>('/api/preferences')
      .then((p) => {
        if (!cancelled) {
          setPrefs(p);
          setLoaded(true);
        }
      })
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [user]);

  useEffect(() => {
    applyTheme(prefs.theme);
    if (prefs.theme !== 'system') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => applyTheme('system');
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, [prefs.theme]);

  const update = useCallback(
    async (patch: Partial<Preferences>) => {
      setPrefs((p) => ({ ...p, ...patch })); // optimistic
      if (!user) return;
      try {
        setPrefs(await api.patch<Preferences>('/api/preferences', patch));
        setError(null);
      } catch (e) {
        setError((e as Error).message);
      }
    },
    [user],
  );

  const value = useMemo(() => ({ prefs, loaded, update, error }), [prefs, loaded, update, error]);
  return <PrefsContext.Provider value={value}>{children}</PrefsContext.Provider>;
}

export function usePreferences(): PrefsState {
  const ctx = useContext(PrefsContext);
  if (!ctx) throw new Error('usePreferences must be used inside <PreferencesProvider>');
  return ctx;
}
