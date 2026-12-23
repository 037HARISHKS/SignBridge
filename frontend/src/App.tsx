import { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router';
import { AppLayout, RequireAuth } from './components/Layout';
import { Spinner } from './components/ui';
import { AuthProvider } from './contexts/AuthContext';
import { PreferencesProvider } from './contexts/PreferencesContext';

// Every page is its own chunk (code splitting); AI libraries load only on pages that use them.
const Landing = lazy(() => import('./pages/Landing'));
const Login = lazy(() => import('./pages/Login'));
const Register = lazy(() => import('./pages/Register'));
const Dashboard = lazy(() => import('./pages/Dashboard'));
const CallRoom = lazy(() => import('./pages/CallRoom'));
const Studio = lazy(() => import('./pages/Studio'));
const Vocabulary = lazy(() => import('./pages/Vocabulary'));
const ModelPerformance = lazy(() => import('./pages/ModelPerformance'));
const History = lazy(() => import('./pages/History'));
const Settings = lazy(() => import('./pages/Settings'));
const NotFound = lazy(() => import('./pages/NotFound'));

function Loading() {
  return (
    <div className="grid min-h-[50vh] place-items-center">
      <Spinner />
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <PreferencesProvider>
          <Suspense fallback={<Loading />}>
            <Routes>
              <Route path="/" element={<Landing />} />
              <Route path="/login" element={<Login />} />
              <Route path="/register" element={<Register />} />
              <Route
                path="/call/:roomId"
                element={
                  <RequireAuth>
                    <CallRoom />
                  </RequireAuth>
                }
              />
              <Route element={<AppLayout />}>
                <Route path="/dashboard" element={<Dashboard />} />
                <Route path="/studio" element={<Studio />} />
                <Route path="/vocabulary" element={<Vocabulary />} />
                <Route path="/model" element={<ModelPerformance />} />
                <Route path="/history" element={<History />} />
                <Route path="/history/:callId" element={<History />} />
                <Route path="/settings" element={<Settings />} />
              </Route>
              <Route path="/join/:roomId" element={<JoinRedirect />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </PreferencesProvider>
      </AuthProvider>
    </BrowserRouter>
  );
}

function JoinRedirect() {
  const roomId = window.location.pathname.split('/').pop() ?? '';
  return <Navigate to={`/call/${roomId}`} replace />;
}
