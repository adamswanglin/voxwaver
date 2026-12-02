import { Fragment, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { toast } from '../stores/toast'
import {
  IconChevron,
  IconPlay,
  IconUpload,
} from '../components/Icons'
import { Slider } from '../components/common/Slider'
import { VoiceAvatar } from '../components/common/VoiceAvatar'
import { LangCombobox } from '../components/common/LangCombobox'
import { buildControls, formatValue, normalizeValues, toRequestParams, type ParamValue } from '../lib/params'
import { useGeneration } from '../stores/generation'
import { useSettings } from '../stores/settings'
import { useView } from '../stores/view'
import { useVoices } from '../stores/voices'
import type { ParamSpec, VoiceView } from '../types'

/** "No constraint" sentinel for the design dropdowns (session state only). */
const ANY = '__any__'

/** Voice Design instruct categories. `id` is the stable i18n key;
 * `value` is the canonical model-facing string (the model normalises
 * Chinese/English/mixed — keep it unchanged so prompts stay identical). */
const DESIGN_CATEGORIES: { key: string; options: { id: string; value: string }[] }[] = [
  {
    key: 'gender',
    options: [
      { id: 'male', value: '男' },
      { id: 'female', value: '女' },
    ],
  },
  {
    key: 'age',
    options: [
      { id: 'child', value: '儿童' },
      { id: 'teen', value: '少年' },
      { id: 'young', value: '青年' },
      { id: 'middle', value: '中年' },
      { id: 'senior', value: '老年' },
    ],
  },
  {
    key: 'pitch',
    options: [
      { id: 'veryLow', value: '极低音调' },
      { id: 'low', value: '低音调' },
      { id: 'mid', value: '中音调' },
      { id: 'high', value: '高音调' },
      { id: 'veryHigh', value: '极高音调' },
    ],
  },
  { key: 'style', options: [{ id: 'whisper', value: '耳语' }] },
  {
    key: 'accent',
    options: [
      { id: 'american', value: 'american accent' },
      { id: 'british', value: 'british accent' },
      { id: 'australian', value: 'australian accent' },
      { id: 'canadian', value: 'canadian accent' },
      { id: 'indian', value: 'indian accent' },
      { id: 'chinese', value: 'chinese accent' },
      { id: 'korean', value: 'korean accent' },
      { id: 'japanese', value: 'japanese accent' },
      { id: 'portuguese', value: 'portuguese accent' },
      { id: 'russian', value: 'russian accent' },
    ],
  },
  {
    key: 'dialect',
    options: [
      { id: 'henan', value: '河南话' },
      { id: 'shaanxi', value: '陕西话' },
      { id: 'sichuan', value: '四川话' },
      { id: 'guizhou', value: '贵州话' },
      { id: 'yunnan', value: '云南话' },
      { id: 'guilin', value: '桂林话' },
      { id: 'jinan', value: '济南话' },
      { id: 'shijiazhuang', value: '石家庄话' },
      { id: 'gansu', value: '甘肃话' },
      { id: 'ningxia', value: '宁夏话' },
      { id: 'qingdao', value: '青岛话' },
      { id: 'dongbei', value: '东北话' },
    ],
  },
]

function ToggleRow({
  label,
  hint,
  value,
  onChange,
  disabled,
}: {
  label: string
  hint?: string
  value: boolean
  onChange: (v: boolean) => void
  disabled?: boolean
}) {
  return (
    <div className={`toggle-row ${disabled ? 'disabled' : ''}`}>
      <div className="toggle-info">
        <span className="toggle-label">{label}</span>
        {hint && <span className="slider-hint">{hint}</span>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={value}
        aria-label={label}
        className={`toggle-switch ${value ? 'on' : ''}`}
        disabled={disabled}
        onClick={() => onChange(!value)}
      >
        <span className="toggle-knob" />
      </button>
    </div>
  )
}

/** One schema-driven control: a switch for bool, a free numeric input for the
 *  `number` widget, a slider for every other numeric parameter. */
function ParamControl({
  spec,
  value,
  onChange,
  disabled,
}: {
  spec: ParamSpec
  value: ParamValue
  onChange: (v: ParamValue) => void
  disabled?: boolean
}) {
  const { t } = useTranslation()
  const label = t(spec.label)
  const hint = t(spec.hint)
  if (spec.type === 'bool') {
    return <ToggleRow label={label} hint={hint} value={value === true} onChange={onChange} disabled={disabled} />
  }
  if (spec.widget === 'number') {
    return (
      <div className="advanced-field">
        <label className="form-label" htmlFor={`adv-${spec.id}`}>
          {label}
        </label>
        <input
          id={`adv-${spec.id}`}
          className="form-input"
          type="number"
          min={spec.min}
          max={spec.max}
          step={spec.step}
          placeholder={t('common.auto')}
          value={typeof value === 'number' ? value : ''}
          disabled={disabled}
          onChange={(e) => {
            const v = Number(e.target.value)
            onChange(e.target.value === '' || !Number.isFinite(v) || v <= spec.min
              ? null
              : Math.min(spec.max, v))
          }}
        />
        {hint && <div className="slider-hint">{hint}</div>}
      </div>
    )
  }
  return (
    <Slider
      label={label}
      value={value as number}
      min={spec.min}
      max={spec.max}
      step={spec.step}
      format={(v) => formatValue(spec, v)}
      onChange={onChange}
      disabled={disabled}
      hint={hint}
    />
  )
}

export function WorkspaceView() {
  const { t } = useTranslation()
  const [text, setText] = useState('')
  const [advOpen, setAdvOpen] = useState(false)
  const [design, setDesign] = useState<Record<string, string>>({})
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const running = useGeneration((s) => s.running)
  const cancelling = useGeneration((s) => s.cancelling)
  const run = useGeneration((s) => s.run)
  const cancel = useGeneration((s) => s.cancel)
  const segments = useGeneration((s) => s.segments)
  const stageText = useGeneration((s) => s.stageText)
  const subText = useGeneration((s) => s.subText)

  const voices = useVoices((s) => s.voices)
  const currentId = useVoices((s) => s.currentId)
  const setCurrent = useVoices((s) => s.setCurrent)
  const modelStatuses = useSettings((s) => s.modelStatuses)
  const modelInstalled = modelStatuses.find((m) => m.active)?.installed
  const modelName =
    modelStatuses.find((m) => m.active)?.displayName ?? 'OmniVoice'
  // sampling params live in 设置-模型设置 now
  const settings = useSettings((s) => s.settings)
  const saveSettings = useSettings((s) => s.save)
  const engineStatus = useSettings((s) => s.engineStatus)
  const setGenParams = useSettings((s) => s.setGenParams)
  const setView = useView((s) => s.setView)
  const setSettingsOpen = useView((s) => s.setSettingsOpen)

  // advanced panel = the active engine's schema; values are kept per Model Kind
  const kind = engineStatus?.kind
  const schema = engineStatus?.params ?? []
  const genParams = (kind && settings?.genParams[kind]) || {}
  const sections = buildControls(schema, genParams)
  const patchGenParams = (id: string, v: ParamValue) => {
    if (kind) setGenParams(kind, { ...genParams, [id]: v })
  }
  const values = normalizeValues(schema, genParams)
  const numParam = (id: string) => {
    const v = values[id]
    return typeof v === 'number' ? v : undefined
  }

  const voice = voices.find((v) => v.id === currentId)
  const charCount = text.trim().length
  // 中文 TTS 经验值 ~4.5 字/秒；speed > 1 产出更短的音频；固定时长优先
  const fixedDuration = numParam('duration')
  const speed = numParam('speed') ?? 1
  const estSeconds = fixedDuration && fixedDuration > 0
    ? Math.ceil(fixedDuration)
    : Math.ceil(charCount / 4.5 / speed)

  const onImportTxt = (f: File | undefined) => {
    if (!f) return
    const reader = new FileReader()
    reader.onload = () => {
      const s = String(reader.result ?? '').replace(/\r\n/g, '\n')
      setText(s.slice(0, 20000))
    }
    reader.readAsText(f)
  }

  const onGenerate = () => {
    if (!modelInstalled) {
      toast.info(t('toasts.installModelFirst'))
      setSettingsOpen(true)
      return
    }
    if (!charCount) {
      toast.info(t('toasts.enterText'))
      return
    }
    setDropdownOpen(false)
    // only OmniVoice takes a style instruct; Higgs clones the voice alone
    const attrs = kind === 'omniVoice'
      ? DESIGN_CATEGORIES.map((c) => {
          const o = c.options.find((o) => o.id === design[c.key])
          return o?.value
        }).filter(Boolean) as string[]
      : []
    run({
      text,
      voiceId: voice?.id ?? null,
      instruct: attrs.length ? attrs.join('，') : null,
      seed: settings?.seed ?? 0,
      params: toRequestParams(schema, genParams),
    })
  }

  return (
    <div className="workspace-layout">
      <div className="text-input-panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">{t('workspace.title')}</h2>
            <p className="panel-subtitle">{t('workspace.subtitle', { model: modelName })}</p>
          </div>
        </div>
        <div className="text-editor-card">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder={t('workspace.placeholder')}
            spellCheck={false}
            disabled={running}
          />
          {running && (
            <div className="gen-overlay">
              <div className="gen-overlay-stage">
                <span>{stageText}</span>
              </div>
              <div className="gen-progress-track">
                {segments.map((s) => (
                  <div
                    key={s.key}
                    className="gen-progress-seg"
                    style={{ background: `${s.color}26` }}
                    title={t(s.labelKey)}
                  >
                    <div
                      className="gen-progress-seg-fill"
                      style={{ width: `${s.fraction * 100}%`, background: s.color }}
                    />
                  </div>
                ))}
              </div>
              <div className="gen-overlay-sub">{subText}</div>
              <button className="gen-cancel-btn" disabled={cancelling} onClick={cancel}>
                {cancelling ? t('workspace.cancelling') : t('workspace.cancelGen')}
              </button>
            </div>
          )}
          <div className="editor-footer">
            <span className="char-count">
              {charCount > 0
                ? `${t('workspace.charCount', { n: charCount })} · ${t('workspace.estAudio', { sec: estSeconds })}`
                : t('workspace.charCount', { n: charCount })}
            </span>
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="upload-btn" disabled={running} onClick={() => fileInput.current?.click()}>
                <IconUpload />
                {t('workspace.importTxt')}
              </button>
              <input
                ref={fileInput}
                type="file"
                accept=".txt,text/plain"
                className="sr-only"
                onChange={(e) => {
                  onImportTxt(e.target.files?.[0])
                  e.target.value = ''
                }}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="params-panel">
        {/* ---- 声音选择 ---- */}
        <div className="param-card" style={{ position: 'relative' }}>
          <div className="param-card-title">{t('workspace.voice')}</div>
          <button
            className="voice-selector"
            disabled={running}
            onClick={() => setDropdownOpen((v) => !v)}
          >
            <span className="voice-avatar">
              <VoiceAvatar name={voice?.name ?? t('voices.none')} icon={voice?.icon ?? null} size={32} />
            </span>
            <span className="voice-info">
              <span
                className="voice-name"
                style={voice ? undefined : { color: 'var(--text-tertiary)' }}
              >
                {voice?.name ?? t('voices.none')}
              </span>
              <span className="voice-meta" style={{ display: 'block' }}>
                {voice && (voice.isClone ? t('voices.cloneTag') : t('voices.preset'))}
              </span>
            </span>
            <IconChevron className={`selector-arrow ${dropdownOpen ? 'open' : ''}`} />
          </button>
          {dropdownOpen && (
            <div className="voice-dropdown">
              {/* explicit way back to no voice: a picked voice stays picked otherwise */}
              <button
                className={`voice-option ${currentId === null ? 'selected' : ''}`}
                onClick={() => {
                  setCurrent(null)
                  setDropdownOpen(false)
                }}
              >
                <span className="voice-avatar">
                  <VoiceAvatar name={t('voices.noVoice')} icon={null} size={32} />
                </span>
                <span className="voice-info">
                  <span
                    className="voice-name"
                    style={currentId === null ? undefined : { color: 'var(--text-secondary)' }}
                  >
                    {t('voices.noVoice')}
                  </span>
                  <span className="voice-meta" style={{ display: 'block' }}>
                    {t('voices.noVoiceMeta')}
                  </span>
                </span>
              </button>
              {voices.map((v) => (
                <VoiceOption
                  key={v.id}
                  v={v}
                  selected={v.id === currentId}
                  onPick={() => {
                    setCurrent(v.id)
                    setDropdownOpen(false)
                  }}
                />
              ))}
              <button
                className="voice-option"
                onClick={() => {
                  setDropdownOpen(false)
                  setView('voices')
                }}
              >
                <span className="voice-info">
                  <span className="voice-name" style={{ color: 'var(--seed-primary)' }}>
                    {t('workspace.manageVoices')}
                  </span>
                </span>
              </button>
            </div>
          )}
        </div>

        {/* ---- 声音设计（instruct 说话人属性；仅 OmniVoice 支持） ---- */}
        {kind === 'omniVoice' && (
          <div className="param-card">
            <div className="param-card-title">{t('workspace.designTitle')}</div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              {DESIGN_CATEGORIES.map((c) => (
                <label key={c.key} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <span style={{ fontSize: 11, color: 'var(--text-tertiary)' }}>{t(`design.${c.key}`)}</span>
                  <select
                    className="form-input form-select"
                    style={{ width: '100%', fontSize: 12, padding: '8px 10px' }}
                    aria-label={t(`design.${c.key}`)}
                    value={design[c.key] ?? ANY}
                    disabled={running}
                    onChange={(e) =>
                      setDesign((d) => ({ ...d, [c.key]: e.target.value }))
                    }
                  >
                    {[ANY, ...c.options.map((o) => o.id)].map((id) => (
                      <option key={id} value={id}>
                        {id === ANY ? t('design.any') : t(`design.${c.key}Opt.${id}`)}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
            <div className="slider-hint" style={{ marginTop: 8 }}>
              {t('workspace.designHint')}
            </div>
          </div>
        )}

        {/* ---- 其他设置（默认折叠） ---- */}
        <div className={`param-card advanced-card ${advOpen ? 'open' : ''}`}>
          <button
            className="advanced-toggle"
            onClick={() => setAdvOpen((v) => !v)}
            disabled={running}
            aria-expanded={advOpen}
          >
            <span className="advanced-toggle-text">
              <span className="advanced-toggle-title">{t('workspace.advancedTitle')}</span>
              <span className="advanced-toggle-sub">{t('workspace.advancedSub')}</span>
            </span>
            <IconChevron className={`selector-arrow ${advOpen ? 'open' : ''}`} />
          </button>

          {advOpen && (
            <div className="advanced-body">
              {/* -- 输出语言（语言标签仅 OmniVoice 支持） -- */}
              {kind === 'omniVoice' && (
                <div className="advanced-field">
                  <label className="form-label" htmlFor="adv-output-lang">
                    {t('workspace.outputLanguage')}
                  </label>
                  <LangCombobox
                    id="adv-output-lang"
                    value={settings?.outputLanguage ?? ''}
                    disabled={running}
                    autoLabel={t('workspace.outputLangAuto')}
                    placeholder={t('workspace.outputLangPlaceholder')}
                    onChange={(v) => {
                      if (settings) void saveSettings({ ...settings, outputLanguage: v })
                    }}
                  />
                  <div className="slider-hint">{t('workspace.outputLangHint')}</div>
                </div>
              )}

              {sections.map((sec) => (
                <Fragment key={sec.key}>
                  <div className="advanced-section">{t(sec.key)}</div>
                  {sec.controls.map(({ spec, value }) => (
                    <ParamControl
                      key={spec.id}
                      spec={spec}
                      value={value}
                      disabled={running}
                      onChange={(v) => patchGenParams(spec.id, v)}
                    />
                  ))}
                </Fragment>
              ))}

              <button
                className="btn-secondary advanced-reset"
                disabled={running}
                onClick={() => kind && setGenParams(kind, {})}
              >
                {t('workspace.reset')}
              </button>
            </div>
          )}
        </div>

        <button className="generate-btn" disabled={running} onClick={onGenerate}>
          {running ? (
            t('workspace.generating')
          ) : (
            <>
              <IconPlay />
              {t('workspace.genBtn')}
            </>
          )}
        </button>
      </div>
    </div>
  )
}

function VoiceOption({
  v,
  selected,
  onPick,
}: {
  v: VoiceView
  selected: boolean
  onPick: () => void
}) {
  const { t } = useTranslation()
  return (
    <button className={`voice-option ${selected ? 'selected' : ''}`} onClick={onPick}>
      <span className="voice-avatar">
        <VoiceAvatar name={v.name} icon={v.icon} size={32} />
      </span>
      <span className="voice-info">
        <span className="voice-name">{v.name}</span>
        <span className="voice-meta" style={{ display: 'block' }}>
          {v.isClone ? t('voices.cloneTag') : t('voices.preset')}
        </span>
      </span>
    </button>
  )
}
