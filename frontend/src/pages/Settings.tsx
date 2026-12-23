import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router';
import { Alert, Button, Card, PageHeader, Select, Toggle } from '../components/ui';
import { useAuth } from '../contexts/AuthContext';
import { usePreferences } from '../contexts/PreferencesContext';
import { api } from '../services/api';
import { SpeechManager } from '../utils/speech';

function Range({ label, value, min, max, step, format, onChange }: { label: string; value: number; min: number; max: number; step: number; format(v: number): string; onChange(v: number): void }) {
  return (
    <label className="block py-2">
      <span className="flex justify-between text-sm font-medium">
        {label}
        <span className="tabular-nums text-slate-500">{format(value)}</span>
      </span>
      <input type="range" className="mt-2 w-full accent-brand-600" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

export default function Settings() {
  const { prefs, update, error } = usePreferences();
  const { logout } = useAuth();
  const navigate = useNavigate();
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const speech = useMemo(() => new SpeechManager({ enabled: true, voiceName: prefs.speech_voice, lang: prefs.speech_lang, rate: prefs.speech_rate }), [prefs.speech_voice, prefs.speech_lang, prefs.speech_rate]);

  useEffect(() => {
    if (!('speechSynthesis' in window)) return;
    const load = () => setVoices(window.speechSynthesis.getVoices());
    load();
    window.speechSynthesis.addEventListener('voiceschanged', load);
    return () => window.speechSynthesis.removeEventListener('voiceschanged', load);
  }, []);

  const deleteCaptions = async () => {
    if (!confirm('Delete all saved captions from your call history?')) return;
    await api.del('/api/calls?captions_only=true');
    setNotice('All saved captions were deleted.');
  };
  const deleteAccount = async () => {
    if (!confirm('Delete your account, preferences, rooms and call history permanently?')) return;
    await api.del('/api/auth/me');
    logout();
    navigate('/');
  };

  return (
    <div className="space-y-6">
      <PageHeader title="Settings" subtitle="Saved to your account and applied on every device you sign in from." />
      {error && <Alert tone="red">{error}</Alert>}
      {notice && <Alert tone="green">{notice}</Alert>}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Appearance">
          <Select label="Theme" value={prefs.theme} onChange={(e) => update({ theme: e.target.value as typeof prefs.theme })}>
            <option value="system">System</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </Select>
          <Range label="Caption text size" value={prefs.caption_font_scale} min={0.75} max={2} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => update({ caption_font_scale: v })} />
        </Card>

        <Card title="Speech" subtitle={speech.supported ? 'Uses your browser’s built-in voices (Web Speech API).' : 'Speech synthesis is not available in this browser; captions still work.'}>
          <Toggle label="Read incoming captions aloud" checked={prefs.speech_enabled} onChange={(v) => update({ speech_enabled: v })} disabled={!speech.supported} />
          <Select label="Voice" value={prefs.speech_voice ?? ''} onChange={(e) => update({ speech_voice: e.target.value || null })} disabled={!voices.length}>
            <option value="">Browser default</option>
            {voices.map((v) => (
              <option key={v.voiceURI} value={v.name}>
                {v.name} ({v.lang})
              </option>
            ))}
          </Select>
          <Select label="Language" className="mt-3" value={prefs.speech_lang} onChange={(e) => update({ speech_lang: e.target.value })}>
            {['en-IN', 'en-GB', 'en-US', 'hi-IN', 'ta-IN'].map((l) => (
              <option key={l}>{l}</option>
            ))}
          </Select>
          <Range label="Speed" value={prefs.speech_rate} min={0.5} max={2} step={0.1} format={(v) => `${v.toFixed(1)}×`} onChange={(v) => update({ speech_rate: v })} />
          <Button size="sm" variant="secondary" disabled={!speech.supported} onClick={() => speech.speak(`test-${Date.now()}`, 'What time is the meeting tomorrow?')}>
            Test voice
          </Button>
        </Card>

        <Card title="Sign recognition" subtitle="Runs entirely in your browser. Lower values use less CPU.">
          <Toggle label="Enable sign recognition by default" description="You can still switch it off during a call; the call continues." checked={prefs.ai_enabled} onChange={(v) => update({ ai_enabled: v })} />
          <Range label="Target sampling rate" value={prefs.target_fps} min={2} max={15} step={1} format={(v) => `${v} FPS`} onChange={(v) => update({ target_fps: v })} />
          <Toggle label="Adaptive sampling" description="Automatically lowers the rate when the computer is busy." checked={prefs.adaptive_fps} onChange={(v) => update({ adaptive_fps: v })} />
          <Select label="MediaPipe processing" value={prefs.delegate} onChange={(e) => update({ delegate: e.target.value as 'GPU' | 'CPU' })}>
            <option value="GPU">Integrated graphics (WebGL) with CPU fallback</option>
            <option value="CPU">CPU only</option>
          </Select>
          <Toggle label="Track upper body (pose)" description="Needed by models trained with pose; costs extra CPU." checked={prefs.use_pose} onChange={(v) => update({ use_pose: v })} />
          <Toggle label="Show landmarks over my video" checked={prefs.show_landmarks} onChange={(v) => update({ show_landmarks: v })} />
          <Range
            label="Confidence threshold"
            value={prefs.confidence_threshold ?? 0}
            min={0}
            max={0.95}
            step={0.05}
            format={(v) => (v === 0 ? 'model recommendation' : `${Math.round(v * 100)}%`)}
            onChange={(v) => update({ confidence_threshold: v === 0 ? null : Math.max(0.05, v) })}
          />
          <Range label="Stability (agreeing predictions before a sign is accepted)" value={prefs.stability_frames} min={1} max={10} step={1} format={(v) => String(v)} onChange={(v) => update({ stability_frames: v })} />
          <Range label="Pause that ends a sentence" value={prefs.sentence_pause_ms} min={500} max={6000} step={250} format={(v) => `${(v / 1000).toFixed(2)} s`} onChange={(v) => update({ sentence_pause_ms: v })} />
        </Card>

        <Card title="Captions & translation">
          <Toggle label="Send captions automatically" description="Off: review and edit each sentence before it is sent." checked={prefs.auto_send_captions} onChange={(v) => update({ auto_send_captions: v })} />
          <Toggle
            label="Polish sentences with a local LLM (Ollama)"
            description="Optional. The LLM may only rephrase; output that adds or drops signed words is rejected and the rule-based sentence is used."
            checked={prefs.llm_refinement}
            onChange={(v) => update({ llm_refinement: v })}
          />
        </Card>

        <Card title="Privacy" subtitle="Your webcam video is processed on this device and never uploaded for recognition.">
          <Toggle label="Save caption history" description="Off by default. When on, captions from your calls are stored with your call history." checked={prefs.save_captions} onChange={(v) => update({ save_captions: v })} />
          <div className="mt-3 flex flex-wrap gap-2">
            <Button size="sm" variant="secondary" onClick={() => void deleteCaptions()}>
              Delete saved captions
            </Button>
            <Button size="sm" variant="danger" onClick={() => void deleteAccount()}>
              Delete account
            </Button>
          </div>
        </Card>
      </div>
    </div>
  );
}
