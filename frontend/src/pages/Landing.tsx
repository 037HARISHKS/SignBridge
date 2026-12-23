import { Captions, Cpu, Hand, Lock, MessageSquareText, Video } from 'lucide-react';
import { Link } from 'react-router';
import { Logo, ThemeToggle } from '../components/Layout';
import { useAuth } from '../contexts/AuthContext';

const FEATURES = [
  { icon: Video, title: 'Peer-to-peer video calls', text: 'WebRTC audio and video between two browsers. The server only relays connection setup; media never touches it.' },
  { icon: Hand, title: 'In-browser sign recognition', text: 'MediaPipe extracts hand and upper-body landmarks; a small GRU model classifies isolated ISL signs on your own device.' },
  { icon: Captions, title: 'Live captions for both sides', text: 'Recognised signs become readable sentences, shared instantly with the other participant over a data channel.' },
  { icon: MessageSquareText, title: 'Speech and typed replies', text: 'Captions can be read aloud with the browser voice; the hearing participant can type replies that appear as captions.' },
  { icon: Cpu, title: 'Runs on ordinary laptops', text: 'No GPU, no paid APIs. Sampling rate adapts to your CPU, and recognition can be switched off while the call continues.' },
  { icon: Lock, title: 'Private by design', text: 'Webcam video is never uploaded for recognition. Caption history is off unless you turn it on, and you can delete it any time.' },
];

export default function Landing() {
  const { user } = useAuth();
  return (
    <div className="min-h-full">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
        <Logo />
        <nav className="flex items-center gap-2">
          <ThemeToggle />
          {user ? (
            <Link to="/dashboard" className="brand-gradient rounded-lg px-4 py-2 text-sm font-medium text-white">
              Open dashboard
            </Link>
          ) : (
            <>
              <Link to="/login" className="rounded-lg px-4 py-2 text-sm font-medium hover:bg-slate-100 dark:hover:bg-slate-800">
                Sign in
              </Link>
              <Link to="/register" className="brand-gradient rounded-lg px-4 py-2 text-sm font-medium text-white">
                Create account
              </Link>
            </>
          )}
        </nav>
      </header>

      <main>
        <section className="mx-auto max-w-6xl px-6 pb-16 pt-10 text-center md:pt-20">
          <p className="mx-auto mb-4 inline-flex rounded-full bg-brand-50 px-3 py-1 text-xs font-medium text-brand-700 dark:bg-brand-900/40 dark:text-brand-200">
            Indian Sign Language · final-year research prototype
          </p>
          <h1 className="mx-auto max-w-3xl text-4xl font-bold tracking-tight md:text-6xl">
            Video calls that <span className="brand-text">understand signs</span>
          </h1>
          <p className="mx-auto mt-5 max-w-2xl text-lg text-slate-600 dark:text-slate-300">
            SignBridge AI helps Deaf and hard-of-hearing signers talk with people who do not know sign language: it recognises
            isolated ISL signs from the webcam and turns them into live captions and speech during a WebRTC call.
          </p>
          <div className="mt-8 flex flex-wrap justify-center gap-3">
            <Link to={user ? '/dashboard' : '/register'} className="brand-gradient rounded-xl px-6 py-3 font-medium text-white shadow-sm">
              {user ? 'Start a meeting' : 'Get started free'}
            </Link>
            <a href="#how" className="rounded-xl px-6 py-3 font-medium ring-1 ring-slate-300 hover:bg-white dark:ring-slate-700 dark:hover:bg-slate-900">
              How it works
            </a>
          </div>
        </section>

        <section aria-labelledby="features" className="mx-auto max-w-6xl px-6 pb-16">
          <h2 id="features" className="sr-only">
            Features
          </h2>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {FEATURES.map(({ icon: Icon, title, text }) => (
              <div key={title} className="rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-800">
                <div className="brand-gradient mb-4 inline-grid h-10 w-10 place-items-center rounded-xl text-white">
                  <Icon className="h-5 w-5" aria-hidden />
                </div>
                <h3 className="font-semibold">{title}</h3>
                <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">{text}</p>
              </div>
            ))}
          </div>
        </section>

        <section id="how" className="mx-auto max-w-6xl px-6 pb-20">
          <h2 className="text-2xl font-semibold">How it works</h2>
          <ol className="mt-6 grid gap-4 md:grid-cols-4">
            {[
              ['Camera', 'Frames are sampled at 4–12 FPS depending on your CPU.'],
              ['Landmarks', 'MediaPipe finds 21 points per hand plus shoulders, elbows and wrists.'],
              ['Recognition', 'A 2-second window of normalised landmarks goes through a GRU (ONNX Runtime Web).'],
              ['Captions', 'Confident signs become glosses, then an English sentence for the other person.'],
            ].map(([title, text], i) => (
              <li key={title} className="rounded-2xl bg-white p-5 ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-800">
                <span className="text-sm font-semibold text-brand-600">Step {i + 1}</span>
                <p className="mt-1 font-semibold">{title}</p>
                <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">{text}</p>
              </li>
            ))}
          </ol>
          <p className="mt-6 rounded-xl bg-amber-50 p-4 text-sm text-amber-900 ring-1 ring-amber-200 dark:bg-amber-900/20 dark:text-amber-100 dark:ring-amber-800">
            <strong>Scope:</strong> this prototype recognises a small vocabulary of isolated signs that it has been trained on. It is not
            a general or continuous ISL translator, and recognition quality depends on the training data collected.
          </p>
        </section>
      </main>
      <footer className="border-t border-slate-200 py-6 text-center text-xs text-slate-500 dark:border-slate-800">
        SignBridge AI · built with WebRTC, MediaPipe and ONNX Runtime Web
      </footer>
    </div>
  );
}
