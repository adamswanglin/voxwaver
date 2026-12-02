export type ViewName = 'workspace' | 'voices' | 'history'

export interface Settings {
  device: string // auto | cpu | metal | cuda
  model: string // active engine
  modelDirs: Record<string, string> // model id -> directory
  /** UI language (zh | en | ja | ...) */
  language: string
  /** TTS output language tag ('' = auto: not passed to the model) */
  outputLanguage: string
  seed: number
  /** Generation-parameter values per Model Kind (keyed by `EngineStatus.kind`) */
  genParams: Record<string, GenParamsMap>
}

export interface VoiceView {
  id: string
  name: string
  tags: string[]
  /** optional emoji icon; null = name-letter fallback */
  icon: string | null
  createdAt: number
  isClone: boolean
  refWav: string | null
  transcript: string | null
  sampleSeconds: number | null
}

export interface GenParams {
  temperature: number
  topP: number
  repetitionPenalty: number
  seed: number
}

export interface HistoryEntry {
  id: string
  text: string
  voiceId: string | null
  voiceName: string
  model: string
  durationSec: number
  fileSize: number
  wavRel: string
  wavAbs: string
  createdAt: number
  /** legacy slots; kept so entries written by older builds still parse */
  params: GenParams
  /** the parameters actually sent, keyed by the engine's schema ids
   *  (absent in entries written before it was tracked) */
  genParams?: Record<string, unknown>
}

/** Engine family (serde camelCase of the backend's `ModelKind`); several
 *  Model Specs (e.g. quantization variants) can share one. */
export type ModelKind = 'omniVoice' | 'higgsTts3'

export interface ModelStatus {
  /** Model Spec id */
  model: string
  displayName: string
  kind: ModelKind
  /** one line shown in the model list (license notes included) */
  description: string
  sizeHint: string
  installed: boolean
  path: string | null
  missingFiles: string[]
  downloading: boolean
  /** true when this is the active engine */
  active: boolean
}

/** Shared tail of a Model Kind's generation-parameter schema: the UI renders
 *  its advanced panel from the list the backend sends. `label` / `hint` /
 *  `section` are i18n keys; consecutive controls sharing a section are
 *  grouped under one header. */
interface ParamMeta {
  id: string
  label: string
  hint: string
  section: string
}

interface ParamNumeric {
  min: number
  max: number
  step: number
  default: number
  /** value suffix shown next to the number ("×", "s"); absent = bare number */
  unit?: string
  /** `number` = free numeric input where empty keeps the engine default; absent = slider */
  widget?: 'number'
}

export type ParamSpec =
  | (ParamMeta & ParamNumeric & { type: 'float' | 'int' })
  | (ParamMeta & { type: 'bool'; default: boolean })

/** Generation parameters keyed by schema id; `null` = keep the engine default. */
export type GenParamsMap = Record<string, unknown>

export interface EngineStatus {
  ready: boolean
  model: string
  kind: ModelKind
  /** parameter schema of the active Model Kind */
  params: ParamSpec[]
  modelDir: string | null
  device: string
}

export interface DeviceProbe {
  metal: boolean
  cuda: boolean
}

export interface StorageStats {
  audioBytes: number
  voicesBytes: number
  modelsBytes: number
}

/** serde tag="stage", snake_case — mirrors tts-common engine::Progress */
export type GenProgress =
  | { stage: 'loading_lm' }
  | { stage: 'loading_codec' }
  | { stage: 'encoding_ref'; seconds: number }
  | { stage: 'chunks'; total: number }
  | { stage: 'prefill'; chunk: number; total: number; tokens: number }
  | { stage: 'generating'; chunk: number; total: number; frames: number; max_frames: number; fps: number }
  | { stage: 'unmasking'; chunk: number; total: number; step: number; total_steps: number }
  | { stage: 'decoding'; chunk: number; total: number; frames_total: number }
  | { stage: 'writing_wav' }
  | { stage: 'done'; frames: number; seconds: number }

export interface DownloadEvent {
  model: string
  file: string
  fileIndex: number
  fileCount: number
  downloaded: number
  total: number
  speedBps: number
  done: boolean
  error: string | null
}

export interface GenerateReq {
  text: string
  voiceId: string | null
  /** OmniVoice style instruction */
  instruct: string | null
  seed: number
  /** Generation parameters keyed by the active engine's schema ids; absent or null entries keep the engine defaults. */
  params?: GenParamsMap
  /** Legacy OmniVoice-only overrides; the backend still accepts this shape
   *  (as an alias of `params`) but the UI no longer sends it. */
  overrides?: GenOverrides
}

/** Per-request generation overrides (mirror of the official
 *  OmniVoiceGenerationConfig). `null` = engine default. */
export interface GenOverrides {
  // Duration & speed
  /** Speaking-speed factor; > 1 produces shorter (faster) audio */
  speed: number | null
  /** Fixed output duration in seconds; overrides speed when set */
  duration: number | null
  // Decoding
  /** Number of iterative unmasking steps */
  numStep: number | null
  /** Classifier-free guidance scale */
  guidanceScale: number | null
  /** Time-step shift for the noise schedule */
  tShift: number | null
  /** Prepend the <|denoise|> tag */
  denoise: boolean | null
  // Sampling
  /** Temperature for mask-position selection; 0 = greedy */
  positionTemperature: number | null
  /** Temperature for token sampling; 0 = greedy */
  classTemperature: number | null
  /** Penalty applied to deeper codebook layers */
  layerPenaltyFactor: number | null
  // Pre/post processing
  /** Remove long silences from the output */
  postprocessOutput: boolean | null
  /** Silence padding per side (seconds) */
  padDuration: number | null
  /** Fade-in/out duration (seconds) */
  fadeDuration: number | null
  // Long-form generation
  /** Target chunk duration (seconds) */
  audioChunkDuration: number | null
  /** Estimated duration (seconds) above which chunking activates */
  audioChunkThreshold: number | null
}
