/** One frame of raw landmarks, exactly as stored in the dataset (see ai/training/features.py). */
export interface RawFrame {
  /** ms timestamp (recording-relative in samples, performance.now() during live recognition) */
  t: number;
  /** subject's left hand: 21 x [x, y, z] in normalised image coords of the UNMIRRORED frame */
  lh: number[][] | null;
  rh: number[][] | null;
  /** 7 x [x, y, z, visibility] (feature_spec.json pose_indices order) */
  pose: number[][] | null;
}

export interface ModelMetadata {
  version: string;
  created_at: string;
  synthetic: boolean;
  /** built-in starter model shipped in the repository (ai/pretrained), not trained on this machine */
  pretrained?: boolean;
  feature_spec: string;
  sequence_length: number;
  feature_dim: number;
  window_seconds: number;
  labels: string[];
  background_label: string | null;
  input_name: string;
  output_name: string;
  recommended_threshold: number;
  recommended_margin: number;
  parameters?: number;
  onnx_bytes?: number;
  split_strategy?: string;
  split_warnings?: string[];
  metrics_summary?: Record<string, number>;
  architecture?: Record<string, unknown>;
  python_ort_cpu_latency_ms?: { mean_ms: number; p50_ms: number; p95_ms: number };
  training?: Record<string, unknown>;
  is_active?: boolean;
}

export interface Prediction {
  t: number;
  probs: Float32Array;
  inferMs: number;
  handRatio: number;
}

export interface RankedLabel {
  label: string;
  p: number;
}
