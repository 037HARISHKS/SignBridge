// Camera / microphone / screen helpers with graceful fallbacks.

export const VIDEO_CONSTRAINTS: MediaTrackConstraints = {
  width: { ideal: 640 },
  height: { ideal: 480 },
  frameRate: { ideal: 24, max: 30 },
  facingMode: 'user',
};

export const AUDIO_CONSTRAINTS: MediaTrackConstraints = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
};

export interface LocalMedia {
  stream: MediaStream;
  hasVideo: boolean;
  hasAudio: boolean;
  error: string | null;
}

function describe(err: unknown): string {
  const name = (err as DOMException)?.name;
  if (name === 'NotAllowedError') return 'Camera/microphone permission was denied. Allow access in the browser address bar.';
  if (name === 'NotFoundError') return 'No camera or microphone was found.';
  if (name === 'NotReadableError') return 'The camera is in use by another application.';
  if (name === 'TimeoutError') return 'The microphone or camera did not respond; continuing with what is available.';
  if (!window.isSecureContext) return 'Camera access needs HTTPS (or http://localhost).';
  return (err as Error)?.message || 'Could not access media devices.';
}

/**
 * getUserMedia that gives up after `ms` (a stuck audio/video driver must not
 * freeze the lobby). A stream that arrives after the timeout is stopped.
 */
function getUserMediaWithTimeout(c: MediaStreamConstraints, ms: number): Promise<MediaStream> {
  return new Promise((resolve, reject) => {
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      reject(Object.assign(new Error('The device did not respond in time.'), { name: 'TimeoutError' }));
    }, ms);
    navigator.mediaDevices.getUserMedia(c).then(
      (stream) => {
        clearTimeout(timer);
        if (timedOut) stopStream(stream);
        else resolve(stream);
      },
      (err) => {
        clearTimeout(timer);
        if (!timedOut) reject(err);
      },
    );
  });
}

/** Try camera+mic, then camera only, then mic only. Never throws. */
export async function getLocalMedia(video: MediaTrackConstraints | false = VIDEO_CONSTRAINTS, audio = true): Promise<LocalMedia> {
  if (!navigator.mediaDevices?.getUserMedia) {
    return { stream: new MediaStream(), hasVideo: false, hasAudio: false, error: describe(new Error('getUserMedia is unavailable')) };
  }
  const attempts: MediaStreamConstraints[] = audio
    ? [
        { video, audio: AUDIO_CONSTRAINTS },
        { video, audio: false },
        { video: false, audio: AUDIO_CONSTRAINTS },
      ]
    : [{ video, audio: false }];
  let firstError: unknown = null;
  for (const c of attempts) {
    if (!c.video && !c.audio) continue;
    try {
      const stream = await getUserMediaWithTimeout(c, 10000);
      return {
        stream,
        hasVideo: stream.getVideoTracks().length > 0,
        hasAudio: stream.getAudioTracks().length > 0,
        error: firstError && c !== attempts[0] ? describe(firstError) : null,
      };
    } catch (err) {
      firstError ??= err;
    }
  }
  return { stream: new MediaStream(), hasVideo: false, hasAudio: false, error: describe(firstError) };
}

export async function getScreen(): Promise<MediaStream | null> {
  if (!navigator.mediaDevices?.getDisplayMedia) return null;
  try {
    return await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: { max: 15 } }, audio: false });
  } catch {
    return null;
  }
}

export function stopStream(stream: MediaStream | null | undefined): void {
  stream?.getTracks().forEach((t) => t.stop());
}
