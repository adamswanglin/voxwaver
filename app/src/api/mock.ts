/**
 * Mock transport for browser dev mode (ADR 0002).
 *
 * Outside Tauri, `api/index.ts` routes every command here instead of
 * `invoke()`. The handlers mirror the Rust commands in
 * `src-tauri/src/cmd/*.rs` — same argument names, payload shapes and error
 * strings — backed by in-memory fixtures, so `pnpm dev` + Playwright can drive
 * the whole UI in Chromium. Voices, history, settings and model installs are
 * mutable for the session; nothing is persisted.
 *
 * Audio: the real backend writes WAVs under `<app-data>/audio/` and serves
 * them through `media://`; the mock hands out pseudo paths under `ROOT` and
 * registers an in-memory Blob for each, which `lib/media.ts` resolves to a
 * blob: URL in browser mode.
 *
 * A command without a handler throws (naming the command) instead of
 * returning undefined: fixtures must stay in sync with the command list.
 * Importing this module has no side effects — fixtures are seeded lazily on
 * the first mocked call — so the Tauri path never touches them.
 */
import type {
  DeviceProbe,
  DownloadEvent,
  EngineStatus,
  GenerateReq,
  GenProgress,
  HistoryEntry,
  ModelKind,
  ModelStatus,
  ParamSpec,
  Settings,
  StorageStats,
  VoiceView,
} from '../types'
import type { CreateVoiceReq, UpdateVoiceReq } from './index'
import { browserMediaBlob, registerBrowserMedia, revokeBrowserMedia } from '../lib/media'
import { encodeWavPcm16, wavDuration } from '../lib/wav'

// ---- command list ----------------------------------------------------------

/** Every command registered in `src-tauri/src/lib.rs` (`generate_handler!`). */
export const COMMANDS = [
  'get_engine_status',
  'generate',
  'cancel_generate',
  'warmup_engine',
  'list_voices',
  'create_voice',
  'update_voice',
  'delete_voice',
  'save_recorded_sample',
  'resolve_voice_name',
  'list_history',
  'search_history',
  'delete_history',
  'export_audio',
  'reveal_audio',
  'storage_stats',
  'get_settings',
  'set_settings',
  'probe_devices',
  'get_model_status',
  'list_model_status',
  'import_local_model',
  'delete_model',
  'download_model',
  'cancel_download',
] as const
export type Command = (typeof COMMANDS)[number]

type Args = Record<string, unknown>
type Handlers = { [K in Command]: (args: Args) => unknown | Promise<unknown> }

let announced = false

/** `invoke()` stand-in for browser mode. Never returns undefined for an
 *  unknown command: throws an Error naming it (and logs it to the console). */
export async function mockInvoke<T>(cmd: Command, args: Args = {}): Promise<T> {
  const handler = (handlers as Partial<Handlers>)[cmd]
  if (!handler) {
    const msg = `[mock-transport] no mock for command "${cmd}" — add a handler in app/src/api/mock.ts (ADR 0002: fixtures must stay in sync with the command list)`
    console.error(msg)
    throw new Error(msg)
  }
  if (!announced) {
    announced = true
    console.info('[voxwaver] browser dev mode: no Tauri runtime detected, commands go to the mock transport (app/src/api/mock.ts)')
  }
  return (await handler(args)) as T
}

/** Does `cmd` have a mock? (Introspection/test helper; unknown names → false.) */
export function hasMock(cmd: string): boolean {
  return Object.hasOwn(handlers, cmd)
}

// ---- event bus (mirrors `app.emit(...)`) ---------------------------------

type Listener = (payload: unknown) => void
const listeners = new Map<string, Set<Listener>>()

/** `listen()` stand-in for browser mode (used by api/events.ts). */
export function mockListen(event: string, cb: Listener): Promise<() => void> {
  let set = listeners.get(event)
  if (!set) {
    set = new Set()
    listeners.set(event, set)
  }
  set.add(cb)
  return Promise.resolve(() => set.delete(cb))
}

function emit(event: string, payload: unknown): void {
  for (const cb of [...(listeners.get(event) ?? [])]) {
    try {
      cb(payload)
    } catch (e) {
      console.error(`[mock-transport] ${event} listener threw`, e)
    }
  }
}

// ---- fixtures ---------------------------------------------------------------

/** Pseudo app-data directory (Tauri: `<app_data_dir>/`), see `state.rs::Dirs`. */
const ROOT = '/mock/voxwaver'
/** Codec output rate (OmniVoice and Higgs both produce 24 kHz). */
const SAMPLE_RATE = 24_000
/** Duration of the fixture tone returned when no engine sidecar is running. */
const FIXTURE_SECONDS = 0.5
/** Acoustic frames per second of both codecs (progress events). */
const FPS = 25
const HOUR = 3_600_000
const DAY = 24 * HOUR

/** Model registry mirror (`models.rs::REGISTRY`). */
interface MockModelSpec {
  model: string
  displayName: string
  kind: ModelKind
  /** must exist for a directory to count as installed */
  requiredFiles: string[]
  /** fetched on download (drives the progress events) */
  downloadFiles: string[]
  sizeBytes: number
  sizeHint: string
  description: string
  /** a ModelScope mirror exists */
  modelscope: boolean
}

const HIGGS_TOKENIZER = 'higgs_tts_v3_tokenizer.json'
const HIGGS_LICENSE = '仅限研究/非商用（boson-higgs-tts3-research-and-non-commercial-license）'
const higgs = (model: string, displayName: string, gguf: string, sizeBytes: number, sizeHint: string): MockModelSpec => ({
  model,
  displayName,
  kind: 'higgsTts3',
  requiredFiles: [gguf, HIGGS_TOKENIZER],
  downloadFiles: [HIGGS_TOKENIZER, gguf],
  sizeBytes,
  sizeHint,
  description: `${displayName} · 24 kHz · GGUF ${sizeHint} · ${HIGGS_LICENSE}`,
  modelscope: false, // mirror not confirmed for this repo (spec: out of scope)
})

const MODELS: MockModelSpec[] = [
  {
    model: 'omnivoice',
    displayName: 'OmniVoice',
    kind: 'omniVoice',
    requiredFiles: ['model.safetensors', 'tokenizer.json', 'audio_tokenizer/model.safetensors'],
    downloadFiles: [
      'config.json',
      'tokenizer.json',
      'tokenizer_config.json',
      'chat_template.jinja',
      'model.safetensors',
      'audio_tokenizer/config.json',
      'audio_tokenizer/model.safetensors',
      'audio_tokenizer/preprocessor_config.json',
    ],
    sizeBytes: 3_355_443_200,
    sizeHint: '~3.3 GB',
    description: 'Qwen3 迭代解码 · 24 kHz · 支持克隆与风格指令',
    modelscope: false,
  },
  higgs('higgs-tts3-q4_k', 'Higgs TTS 3 (Q4_K)', 'higgs-v3-tts-q4_k.gguf', 2_807_141_728, '2.8 GB'),
  higgs('higgs-tts3-q6_k', 'Higgs TTS 3 (Q6_K)', 'higgs-v3-tts-q6_k.gguf', 3_978_182_624, '4.0 GB'),
  higgs('higgs-tts3-q8_0', 'Higgs TTS 3 (Q8_0)', 'higgs-v3-tts-q8_0.gguf', 5_078_005_088, '5.1 GB'),
]

/** Parameter schemas per Model Kind, mirroring `engine/params.rs::schema_for`. */
const PARAM_SCHEMA: Record<ModelKind, ParamSpec[]> = {
  omniVoice: [
    { id: 'speed', type: 'float', min: 0.5, max: 2, step: 0.05, default: 1, unit: '×', label: 'workspace.speed', hint: 'workspace.speedHint', section: 'workspace.secSpeed' },
    { id: 'duration', type: 'float', min: 0, max: 300, step: 0.5, default: 0, widget: 'number', label: 'workspace.fixedDuration', hint: 'workspace.fixedDurationHint', section: 'workspace.secSpeed' },
    { id: 'numStep', type: 'int', min: 4, max: 64, step: 1, default: 32, label: 'workspace.numStep', hint: 'workspace.numStepHint', section: 'workspace.decoding' },
    { id: 'guidanceScale', type: 'float', min: 0, max: 5, step: 0.1, default: 2, label: 'workspace.guidance', hint: 'workspace.guidanceHint', section: 'workspace.decoding' },
    { id: 'tShift', type: 'float', min: 0.02, max: 0.5, step: 0.01, default: 0.1, label: 'workspace.tShift', hint: 'workspace.tShiftHint', section: 'workspace.decoding' },
    { id: 'positionTemperature', type: 'float', min: 0, max: 10, step: 0.5, default: 5, label: 'workspace.positionTemp', hint: 'workspace.positionTempHint', section: 'workspace.sampling' },
    { id: 'classTemperature', type: 'float', min: 0, max: 2, step: 0.05, default: 0, label: 'workspace.classTemp', hint: 'workspace.classTempHint', section: 'workspace.sampling' },
    { id: 'layerPenaltyFactor', type: 'float', min: 0, max: 10, step: 0.5, default: 5, label: 'workspace.layerPenalty', hint: 'workspace.layerPenaltyHint', section: 'workspace.sampling' },
    { id: 'denoise', type: 'bool', default: true, label: 'workspace.denoise', hint: 'workspace.denoiseHint', section: 'workspace.outputProc' },
    { id: 'postprocessOutput', type: 'bool', default: true, label: 'workspace.postprocess', hint: 'workspace.postprocessHint', section: 'workspace.outputProc' },
    { id: 'padDuration', type: 'float', min: 0, max: 0.5, step: 0.01, default: 0.1, unit: 's', label: 'workspace.pad', hint: 'workspace.padHint', section: 'workspace.outputProc' },
    { id: 'fadeDuration', type: 'float', min: 0, max: 0.5, step: 0.01, default: 0.1, unit: 's', label: 'workspace.fade', hint: 'workspace.fadeHint', section: 'workspace.outputProc' },
    { id: 'audioChunkDuration', type: 'float', min: 5, max: 30, step: 1, default: 15, unit: 's', label: 'workspace.chunkDur', hint: 'workspace.chunkDurHint', section: 'workspace.chunking' },
    { id: 'audioChunkThreshold', type: 'float', min: 10, max: 60, step: 5, default: 30, unit: 's', label: 'workspace.chunkThresh', hint: 'workspace.chunkThreshHint', section: 'workspace.chunking' },
  ],
  higgsTts3: [
    { id: 'temperature', type: 'float', min: 0, max: 2, step: 0.05, default: 0.8, label: 'workspace.temperature', hint: 'workspace.temperatureHint', section: 'workspace.sampling' },
    { id: 'topK', type: 'int', min: 1, max: 1024, step: 1, default: 50, label: 'workspace.topK', hint: 'workspace.topKHint', section: 'workspace.sampling' },
    { id: 'maxNewTokens', type: 'int', min: 25, max: 4096, step: 25, default: 1024, label: 'workspace.maxNewTokens', hint: 'workspace.maxNewTokensHint', section: 'workspace.length' },
  ],
}

interface MockState {
  settings: Settings
  voices: VoiceView[]
  /** newest first (mirrors `load_history_in`) */
  history: HistoryEntry[]
  /** installed model id → directory (downloaded or imported) */
  installs: Map<string, string>
  generating: boolean
  genCancelled: boolean
  downloading: boolean
  dlCancelled: boolean
  dlModel: string | null
  /** `kind:voiceId` keys whose reference is already encoded (drives `encoding_ref`) */
  encodedVoices: Set<string>
  /** durations of samples persisted through `save_recorded_sample`, by path */
  sampleSeconds: Map<string, number>
}

let state: MockState | null = null

/** Lazily seeded so importing the module inside Tauri stays side-effect free. */
function db(): MockState {
  if (state) return state
  const now = Date.now()
  const voices: VoiceView[] = [
    {
      id: 'v-xiaoya',
      name: '小雅',
      tags: ['clone'],
      icon: '🎙️',
      createdAt: now - 5 * DAY,
      isClone: true,
      refWav: `${ROOT}/voices/v-xiaoya/ref.wav`,
      transcript: '大家好，我是小雅，很高兴为你朗读这段文字。',
      sampleSeconds: 6.4,
    },
    {
      // id "default" = no reference voice (see cmd/tts.rs `voice_name`)
      id: 'default',
      name: '默认音色',
      tags: ['preset'],
      icon: null,
      createdAt: 0,
      isClone: false,
      refWav: null,
      transcript: null,
      sampleSeconds: null,
    },
  ]
  registerBrowserMedia(voices[0].refWav!, toneWav(voices[0].sampleSeconds!, 220, 0.2))
  const history: HistoryEntry[] = [
    fixtureEntry('欢迎使用 VoxWeaver，这是一条浏览器开发模式的示例记录。', 'v-xiaoya', now - 2 * HOUR, 1.2, 330),
    fixtureEntry('今天天气不错，适合出去走走。', null, now - DAY, 0.9, 440),
    fixtureEntry('This is an English sample entry from the mock history.', 'default', now - 3 * DAY, 0.7, 550),
  ].map((e) => ({ ...e, voiceName: voiceNameOf(voices, e.voiceId) }))
  const omnivoice = MODELS[0].model
  const modelDir = `${ROOT}/models/${omnivoice}`
  state = {
    settings: {
      device: 'metal',
      model: omnivoice,
      modelDirs: { [omnivoice]: modelDir },
      language: 'zh',
      outputLanguage: '',
      seed: 0,
      genParams: {},
    },
    voices,
    history,
    installs: new Map([[omnivoice, modelDir]]),
    generating: false,
    genCancelled: false,
    downloading: false,
    dlCancelled: false,
    dlModel: null,
    encodedVoices: new Set(),
    sampleSeconds: new Map(),
  }
  return state
}

// ---- helpers -------------------------------------------------------------------

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms))

class Cancelled extends Error {
  constructor() {
    super('cancelled') // the sentinel the Rust backend and the UI grep for
    this.name = 'Cancelled'
  }
}

function checkCancel(s: MockState): void {
  if (s.genCancelled) throw new Cancelled()
}

function uuid(): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now().toString(16)}-${Math.random().toString(16).slice(2)}`
}

/** Short tone bursts (C5 / E5 / G5 with 10 ms fades) — a speech-like envelope
 *  on the waveform, exactly `seconds` long. */
function toneWav(seconds: number, baseHz = 523.25, burstSec = 0.12): Blob {
  const n = Math.round(seconds * SAMPLE_RATE)
  const out = new Float32Array(n)
  const burst = Math.round(burstSec * SAMPLE_RATE)
  const gap = Math.round(0.03 * SAMPLE_RATE)
  const fade = Math.round(0.01 * SAMPLE_RATE)
  const ratios = [1, 1.25, 1.5]
  for (let t = 0, k = 0; t + burst <= n; t += burst + gap, k++) {
    const f = baseHz * ratios[k % ratios.length]
    for (let i = 0; i < burst; i++) {
      const env = Math.min(1, i / fade, (burst - i) / fade)
      out[t + i] = 0.6 * env * Math.sin((2 * Math.PI * f * i) / SAMPLE_RATE)
    }
  }
  return encodeWavPcm16(out, SAMPLE_RATE)
}

/** Store an entry's audio: registers the blob under its pseudo path and fills
 *  the derived fields (`wavAbs`, `wavRel`, duration, size) like `run_generate`. */
function persistAudio(entry: HistoryEntry, blob: Blob, durationSec: number): HistoryEntry {
  const wavAbs = `${ROOT}/audio/${entry.id}.wav`
  registerBrowserMedia(wavAbs, blob)
  return {
    ...entry,
    wavAbs,
    wavRel: `audio/${entry.id}.wav`,
    durationSec,
    fileSize: blob.size,
  }
}

function fixtureEntry(text: string, voiceId: string | null, createdAt: number, seconds: number, baseHz: number): HistoryEntry {
  return persistAudio(
    {
      id: uuid(),
      text,
      voiceId,
      voiceName: '',
      model: MODELS[0].model,
      durationSec: 0,
      fileSize: 0,
      wavRel: '',
      createdAt,
      // s1-era slots kept in the persisted schema; the engine ignores them
      params: { temperature: 0, topP: 0, repetitionPenalty: 0, seed: 0 },
      wavAbs: '',
    },
    toneWav(seconds, baseHz),
    seconds,
  )
}

/** Mirrors cmd/tts.rs `voice_name`: '' for no/default voice, a sentinel for unknown ids. */
function voiceNameOf(voices: VoiceView[], id: string | null | undefined): string {
  if (!id || id === 'default') return ''
  return voices.find((v) => v.id === id)?.name ?? '未知声音'
}

/** The voice a generate request refers to, if any (null/""/"default" = none). */
function refVoiceOf(s: MockState, id: string | null | undefined): VoiceView | undefined {
  if (!id || id === 'default') return undefined
  return s.voices.find((v) => v.id === id)
}

function snapshotSettings(s: MockState): Settings {
  return { ...s.settings, modelDirs: { ...s.settings.modelDirs } }
}

function modelSpec(model: string): MockModelSpec {
  const spec = MODELS.find((m) => m.model === model)
  if (!spec) throw new Error(`unknown model "${model}"`)
  return spec
}

/** `models::status_for`: installed / missing files / downloading / active. */
function modelStatusOf(s: MockState, model: string): ModelStatus {
  const spec = modelSpec(model)
  const path = s.installs.get(model) ?? null
  return {
    model: spec.model,
    displayName: spec.displayName,
    kind: spec.kind,
    installed: path !== null,
    path,
    missingFiles: path === null ? [...spec.requiredFiles] : [],
    downloading: s.downloading && s.dlModel === model,
    active: s.settings.model === model,
    sizeHint: spec.sizeHint,
    description: spec.description,
  }
}

// ---- engine sidecar hook (ADR 0002; the server is the `higgs_serve` example) ----

const SIDECAR = 'http://127.0.0.1:8765'

/** On-disk reference clip sent for fixture voices (`VITE_MOCK_REF_WAV`): the
 *  sidecar cannot read the browser blobs the fixtures audition with. Its
 *  transcript (`VITE_MOCK_REF_TRANSCRIPT`) overrides the fixture's, which
 *  describes a different clip. */
const SIDECAR_REF_WAV: string | null = import.meta.env.VITE_MOCK_REF_WAV || null
const SIDECAR_REF_TRANSCRIPT: string | null = import.meta.env.VITE_MOCK_REF_TRANSCRIPT || null

/** The sidecar is a Higgs engine: only Higgs requests go to it. */
async function sidecarFor(model: string): Promise<boolean> {
  return modelSpec(model).kind === 'higgsTts3' && sidecarAvailable()
}

/** `GET /health` with a 300 ms budget; anything but a 2xx = no sidecar. */
async function sidecarAvailable(): Promise<boolean> {
  const ac = new AbortController()
  const timer = setTimeout(() => ac.abort(), 300)
  try {
    const res = await fetch(`${SIDECAR}/health`, { signal: ac.signal })
    return res.ok
  } catch {
    return false
  } finally {
    clearTimeout(timer)
  }
}

/**
 * Synthesize `req`: when the active model is a Higgs one and the engine
 * sidecar answers `/health`, `POST /generate`
 * `{ text, params, refAudioPath, refTranscript, seed }` and use its
 * `audio/wav` body (sidecar failures surface as generation errors);
 * otherwise return the fixture tone. Streams `generating` progress meanwhile (open-ended frame count
 * for the sidecar, which has no progress channel).
 */
async function synthesize(
  s: MockState,
  req: GenerateReq,
  voice: VoiceView | undefined,
  settings: Settings,
  progress: (p: GenProgress) => void,
): Promise<{ blob: Blob; source: 'sidecar' | 'fixture' }> {
  if (!(await sidecarFor(settings.model))) {
    const frames = Math.round(FIXTURE_SECONDS * FPS)
    for (let f = 1; f <= frames; f++) {
      checkCancel(s)
      progress({ stage: 'generating', chunk: 1, total: 1, frames: f, max_frames: frames, fps: FPS })
      await sleep(60)
    }
    return { blob: toneWav(FIXTURE_SECONDS), source: 'fixture' }
  }

  const ac = new AbortController()
  let frames = 0
  const heartbeat = setInterval(() => {
    if (s.genCancelled) ac.abort()
    else {
      frames += Math.round(FPS / 4)
      progress({ stage: 'generating', chunk: 1, total: 1, frames, max_frames: frames + FPS, fps: FPS })
    }
  }, 250)
  try {
    const res = await fetch(`${SIDECAR}/generate`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        text: req.text,
        params: {
          ...req.params,
          instruct: req.instruct ?? null,
          lang: settings.outputLanguage || null,
        },
        refAudioPath: voice?.refWav ? (SIDECAR_REF_WAV ?? voice.refWav) : null,
        refTranscript: voice?.refWav ? (SIDECAR_REF_TRANSCRIPT ?? voice.transcript ?? null) : null,
        seed: req.seed,
      }),
      signal: ac.signal,
    })
    if (!res.ok) throw new Error(`sidecar /generate HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`)
    const blob = await res.blob()
    if (!blob.size) throw new Error('sidecar returned an empty audio body')
    return { blob, source: 'sidecar' }
  } catch (e) {
    if (s.genCancelled) throw new Cancelled()
    throw e
  } finally {
    clearInterval(heartbeat)
  }
}

// ---- command handlers (one per Rust command) ---------------------------------

/** cmd/tts.rs `generate`: progress → audio → history entry → `gen://done`. */
async function generate(req: GenerateReq): Promise<HistoryEntry> {
  const s = db()
  if (s.generating) throw new Error('已有生成任务进行中')
  const text = req.text.trim()
  if (!text) throw new Error('文本不能为空')
  s.generating = true
  s.genCancelled = false
  const settings = snapshotSettings(s)
  const voice = refVoiceOf(s, req.voiceId)
  const progress = (p: GenProgress) => emit('gen://progress', p)
  try {
    progress({ stage: 'loading_lm' })
    await sleep(700)
    checkCancel(s)
    progress({ stage: 'loading_codec' })
    await sleep(350)
    checkCancel(s)
    // reference codes are cached per voice AND engine kind (cmd/tts.rs)
    const refKey = `${modelSpec(settings.model).kind}:${voice?.id}`
    if (voice && !s.encodedVoices.has(refKey)) {
      progress({ stage: 'encoding_ref', seconds: voice.sampleSeconds ?? 0 })
      await sleep(500)
      checkCancel(s)
      s.encodedVoices.add(refKey)
    }
    progress({ stage: 'prefill', chunk: 1, total: 1, tokens: 32 + text.length })
    await sleep(300)
    checkCancel(s)

    const { blob, source } = await synthesize(s, req, voice, settings, progress)
    const seconds = (await wavDuration(blob)) || FIXTURE_SECONDS
    const frames = Math.round(seconds * FPS)
    progress({ stage: 'decoding', chunk: 1, total: 1, frames_total: frames })
    await sleep(300)
    checkCancel(s)
    progress({ stage: 'writing_wav' })
    await sleep(150)
    checkCancel(s)

    const entry = persistAudio(
      {
        id: uuid(),
        text,
        voiceId: req.voiceId ?? null,
        voiceName: voiceNameOf(s.voices, req.voiceId),
        model: settings.model,
        durationSec: 0,
        fileSize: 0,
        wavRel: '',
        createdAt: Date.now(),
        params: { temperature: 0, topP: 0, repetitionPenalty: 0, seed: req.seed },
        genParams: { ...req.params },
        wavAbs: '',
      },
      blob,
      seconds,
    )
    s.history.unshift(entry)
    progress({ stage: 'done', frames, seconds })
    emit('gen://done', entry)
    console.info(`[mock-transport] generate via ${source}: ${seconds.toFixed(2)} s → ${entry.wavAbs}`)
    return entry
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e)
    emit('gen://error', { message, cancelled: message.includes('cancelled') })
    throw e
  } finally {
    s.generating = false
  }
}

/** Emit `voice://encoding` log lines like the reference encoder does. */
async function encodeReference(seconds: number): Promise<void> {
  emit('voice://encoding', 'loading model…')
  await sleep(250)
  emit('voice://encoding', `encoding reference audio (${seconds.toFixed(1)} s)…`)
  await sleep(500)
  emit('voice://encoding', 'done')
}

/** The Blob behind a clone sample: the recorded/uploaded one when the path
 *  came from `save_recorded_sample`, else a synthesized stand-in. */
function sampleBlob(samplePath: string, seconds: number): Blob {
  return browserMediaBlob(samplePath) ?? toneWav(seconds, 220, 0.2)
}

/** cmd/voices.rs `create_voice` (validation order and messages mirrored). */
async function createVoice(req: CreateVoiceReq): Promise<VoiceView> {
  const s = db()
  if (!req.name.trim()) throw new Error('声音名称不能为空')
  if (!req.transcript.trim()) throw new Error('请填写样本的转写文本')
  if (!req.samplePath) throw new Error('样本文件不存在')
  const seconds = s.sampleSeconds.get(req.samplePath) ?? 6.0
  await encodeReference(seconds)
  const id = uuid()
  const refWav = `${ROOT}/voices/${id}/ref.wav`
  registerBrowserMedia(refWav, sampleBlob(req.samplePath, seconds))
  const voice: VoiceView = {
    id,
    name: req.name.trim(),
    tags: ['clone'],
    icon: req.icon?.trim() || null,
    createdAt: Date.now(),
    isClone: true,
    refWav,
    transcript: req.transcript.trim(),
    sampleSeconds: seconds,
  }
  s.voices.push(voice)
  return { ...voice }
}

/** cmd/voices.rs `update_voice`: metadata always, reference only with a new sample. */
async function updateVoice(req: UpdateVoiceReq): Promise<VoiceView> {
  const s = db()
  if (!req.name.trim()) throw new Error('声音名称不能为空')
  if (!req.transcript.trim()) throw new Error('请填写样本的转写文本')
  const samplePath = req.samplePath?.trim() || null
  const voice = s.voices.find((v) => v.id === req.id)
  if (!voice) throw new Error('声音不存在')
  voice.name = req.name.trim()
  voice.icon = req.icon?.trim() || null
  voice.transcript = req.transcript.trim()
  if (samplePath) {
    const seconds = s.sampleSeconds.get(samplePath) ?? 6.0
    await encodeReference(seconds)
    voice.sampleSeconds = seconds
    voice.refWav = `${ROOT}/voices/${voice.id}/ref.wav`
    registerBrowserMedia(voice.refWav, sampleBlob(samplePath, seconds))
  }
  return { ...voice }
}

/** cmd/settings.rs `set_settings`: the resident engine reloads only when its
 *  configuration (model / device / model dir) changed. */
function setSettings(s: MockState, next: Settings): boolean {
  const prev = s.settings
  const needsReload =
    next.model !== prev.model ||
    next.device !== prev.device ||
    next.modelDirs[next.model] !== prev.modelDirs[prev.model]
  s.settings = { ...next, modelDirs: { ...next.modelDirs } }
  return needsReload
}

/** cmd/model_dl.rs `download_model`: per-file progress over `model://download`,
 *  then point the settings at the fresh copy. */
async function downloadModel(s: MockState, model: string, source: string): Promise<void> {
  const spec = modelSpec(model)
  if (source !== 'hf' && source !== 'modelscope') throw new Error(`unknown source "${source}" (hf|modelscope)`)
  if (source === 'modelscope' && !spec.modelscope) {
    throw new Error(`${spec.displayName} 没有魔搭 ModelScope 镜像，请使用 HuggingFace 源`)
  }
  if (s.downloading) throw new Error('已有下载任务进行中')
  s.downloading = true
  s.dlModel = model
  s.dlCancelled = false
  const evt = (fileIndex: number, downloaded: number, total: number, done: boolean, error: string | null = null): DownloadEvent => ({
    model,
    file: spec.downloadFiles[fileIndex],
    fileIndex,
    fileCount: spec.downloadFiles.length,
    downloaded,
    total,
    speedBps: total / 0.4, // 5 ticks × 80 ms per file
    done,
    error,
  })
  try {
    // the model size is spread over its files; the weight file(s) dominate
    const isWeights = (f: string) => /\.(safetensors|gguf)$/.test(f)
    const weights = spec.downloadFiles.filter(isWeights).length || 1
    const perFile = (f: string) => (isWeights(f) ? spec.sizeBytes / weights : Math.round(spec.sizeBytes * 0.0004))
    for (let i = 0; i < spec.downloadFiles.length; i++) {
      const total = perFile(spec.downloadFiles[i])
      for (let pct = 0; pct <= 100; pct += 20) {
        if (s.dlCancelled) {
          emit('model://download', evt(i, 0, 0, false, 'cancelled'))
          throw new Cancelled()
        }
        await sleep(80)
        emit('model://download', evt(i, Math.round((total * pct) / 100), total, pct === 100))
      }
    }
    const dir = `${ROOT}/models/${model}`
    s.installs.set(model, dir)
    setSettings(s, { ...snapshotSettings(s), modelDirs: { ...s.settings.modelDirs, [model]: dir } })
  } finally {
    s.downloading = false
    s.dlModel = null
  }
}

const handlers: Handlers = {
  // ---- tts ----
  get_engine_status: () => {
    const s = db()
    const kind = modelSpec(s.settings.model).kind
    const status: EngineStatus = {
      ready: true,
      model: s.settings.model,
      kind,
      params: PARAM_SCHEMA[kind],
      modelDir: s.settings.modelDirs[s.settings.model] ?? null,
      device: s.settings.device,
    }
    return status
  },
  generate: (a) => generate(a.req as GenerateReq),
  cancel_generate: () => {
    db().genCancelled = true
  },
  warmup_engine: async () => {
    await sleep(400)
  },

  // ---- voices ----
  list_voices: () => db().voices.map((v) => ({ ...v })),
  create_voice: (a) => createVoice(a.req as CreateVoiceReq),
  update_voice: (a) => updateVoice(a.req as UpdateVoiceReq),
  delete_voice: (a) => {
    const s = db()
    const i = s.voices.findIndex((v) => v.id === a.id)
    if (i < 0) throw new Error('声音不存在')
    const [gone] = s.voices.splice(i, 1)
    if (gone.refWav) revokeBrowserMedia(gone.refWav)
    for (const k of s.encodedVoices) if (k.endsWith(`:${gone.id}`)) s.encodedVoices.delete(k)
  },
  save_recorded_sample: (a) => {
    const s = db()
    const sampleRate = a.sampleRate as number
    const samples = (a.samples as number[]) ?? []
    if (!samples.length) throw new Error('录音数据为空')
    const path = `${ROOT}/samples/${uuid()}.wav`
    registerBrowserMedia(path, encodeWavPcm16(Float32Array.from(samples), sampleRate))
    s.sampleSeconds.set(path, samples.length / sampleRate)
    return path
  },
  resolve_voice_name: (a) => voiceNameOf(db().voices, a.id as string | null),

  // ---- history ----
  list_history: () => db().history.map((e) => ({ ...e, params: { ...e.params } })),
  search_history: (a) => {
    const needle = String(a.query ?? '').trim().toLowerCase()
    const all = db().history
    // same grep-the-raw-JSON semantics as `search_history_in`
    return all
      .filter((e) => !needle || JSON.stringify(e).toLowerCase().includes(needle))
      .map((e) => ({ ...e, params: { ...e.params } }))
  },
  delete_history: (a) => {
    const s = db()
    const ids = new Set(a.ids as string[])
    const gone = s.history.filter((e) => ids.has(e.id))
    s.history = s.history.filter((e) => !ids.has(e.id))
    gone.forEach((e) => revokeBrowserMedia(e.wavAbs))
  },
  export_audio: (a) => {
    // a browser cannot write into `destDir` (nor transcode to MP3); report how
    // many of the selected entries exist, which is what the UI toasts
    const ids = new Set(a.ids as string[])
    return db().history.filter((e) => ids.has(e.id)).length
  },
  reveal_audio: (a) => {
    const e = db().history.find((h) => h.id === a.id)
    if (!e) throw new Error('音频文件不存在')
    console.info(`[mock-transport] reveal_audio → ${e.wavAbs}`)
  },
  storage_stats: () => {
    const s = db()
    const size = (p: string | null) => (p ? (browserMediaBlob(p)?.size ?? 0) : 0)
    const stats: StorageStats = {
      audioBytes: s.history.reduce((n, e) => n + size(e.wavAbs), 0),
      voicesBytes: s.voices.reduce((n, v) => n + size(v.refWav) + 512, 0),
      modelsBytes: [...s.installs.keys()].reduce((n, m) => n + modelSpec(m).sizeBytes, 0),
    }
    return stats
  },

  // ---- settings & model ----
  get_settings: () => snapshotSettings(db()),
  set_settings: (a) => setSettings(db(), a.settings as Settings),
  probe_devices: (): DeviceProbe => ({ metal: true, cuda: false }),
  get_model_status: (a) => {
    const s = db()
    const requested = typeof a.model === 'string' && a.model ? a.model : s.settings.model
    // unknown ids fall back to the active model, like `kind_from_id` → None does
    return modelStatusOf(s, MODELS.some((m) => m.model === requested) ? requested : s.settings.model)
  },
  list_model_status: () => {
    const s = db()
    return MODELS.map((m) => modelStatusOf(s, m.model))
  },
  import_local_model: (a) => {
    // no native folder picker in a browser: the model simply becomes installed
    const s = db()
    const model = a.model as string
    modelSpec(model) // unknown model → error
    const dir = `${ROOT}/models/${model}`
    s.installs.set(model, dir)
    setSettings(s, { ...snapshotSettings(s), modelDirs: { ...s.settings.modelDirs, [model]: dir } })
    return dir
  },
  delete_model: (a) => {
    const s = db()
    const model = a.model as string
    modelSpec(model) // unknown model → error
    s.installs.delete(model)
    const dirs = { ...s.settings.modelDirs }
    delete dirs[model]
    setSettings(s, { ...snapshotSettings(s), modelDirs: dirs })
  },
  download_model: (a) => downloadModel(db(), a.model as string, a.source as string),
  cancel_download: () => {
    db().dlCancelled = true
  },
}
