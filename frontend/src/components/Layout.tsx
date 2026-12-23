import { BarChart3, BookOpen, History, LayoutDashboard, LogOut, Moon, ScanLine, Settings, Sun } from 'lucide-react';
import { NavLink, Navigate, Outlet, useLocation } from 'react-router';
import { useAuth } from '../contexts/AuthContext';
import { usePreferences } from '../contexts/PreferencesContext';
import { Spinner, cx } from './ui';

export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2 font-semibold">
      <img src="/favicon.svg" alt="" className="h-7 w-7" />
      {!compact && (
        <span>
          SignBridge <span className="brand-text">AI</span>
        </span>
      )}
    </span>
  );
}

const NAV = [
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/studio', label: 'Recognition Studio', icon: ScanLine },
  { to: '/vocabulary', label: 'Vocabulary', icon: BookOpen },
  { to: '/model', label: 'Model performance', icon: BarChart3 },
  { to: '/history', label: 'Call history', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export function ThemeToggle() {
  const { prefs, update } = usePreferences();
  const dark = document.documentElement.classList.contains('dark');
  return (
    <button
      type="button"
      onClick={() => update({ theme: dark ? 'light' : 'dark' })}
      className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"
      aria-label={`Switch to ${dark ? 'light' : 'dark'} theme (currently ${prefs.theme})`}
    >
      {dark ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}
    </button>
  );
}

/** Redirects to /login when signed out, remembering where the user wanted to go. */
export function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const loc = useLocation();
  if (loading) {
    return (
      <div className="grid h-full place-items-center">
        <Spinner />
      </div>
    );
  }
  if (!user) return <Navigate to={`/login?next=${encodeURIComponent(loc.pathname + loc.search)}`} replace />;
  return <>{children}</>;
}

export function AppLayout() {
  const { user, logout } = useAuth();
  return (
    <RequireAuth>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2">
        Skip to content
      </a>
      <div className="flex min-h-full">
        <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col border-r border-slate-200 bg-white px-3 py-4 md:flex dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-6 px-2">
            <Logo />
          </div>
          <nav aria-label="Main" className="flex flex-1 flex-col gap-1">
            {NAV.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  cx(
                    'flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition',
                    isActive ? 'bg-brand-50 text-brand-700 dark:bg-brand-900/40 dark:text-brand-200' : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800',
                  )
                }
              >
                <Icon className="h-4 w-4" aria-hidden />
                {label}
              </NavLink>
            ))}
          </nav>
          <div className="mt-4 flex items-center justify-between border-t border-slate-200 px-2 pt-4 dark:border-slate-800">
            <div className="min-w-0">
              <p className="truncate text-sm font-medium">{user?.display_name}</p>
              <p className="truncate text-xs text-slate-500">{user?.email}</p>
            </div>
            <div className="flex">
              <ThemeToggle />
              <button type="button" onClick={logout} className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800" aria-label="Sign out">
                <LogOut className="h-5 w-5" />
              </button>
            </div>
          </div>
        </aside>
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 md:hidden dark:border-slate-800 dark:bg-slate-900">
            <Logo />
            <div className="flex">
              <ThemeToggle />
              <button type="button" onClick={logout} className="rounded-lg p-2 text-slate-500" aria-label="Sign out">
                <LogOut className="h-5 w-5" />
              </button>
            </div>
          </header>
          <nav aria-label="Main (mobile)" className="flex gap-1 overflow-x-auto border-b border-slate-200 bg-white px-2 py-2 md:hidden dark:border-slate-800 dark:bg-slate-900">
            {NAV.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) => cx('flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium', isActive ? 'bg-brand-50 text-brand-700 dark:bg-brand-900/40 dark:text-brand-200' : 'text-slate-600 dark:text-slate-300')}
              >
                <Icon className="h-4 w-4" aria-hidden />
                {label}
              </NavLink>
            ))}
          </nav>
          <main id="main" className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 md:px-8 md:py-8">
            <Outlet />
          </main>
        </div>
      </div>
    </RequireAuth>
  );
}
