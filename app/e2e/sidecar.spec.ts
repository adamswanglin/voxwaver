import { readFileSync } from 'node:fs'
import { expect, test } from '@playwright/test'
import {
  activateOtherModel,
  body,
  dragTo,
  escapeRegExp,
  HIGGS_SLIDERS_ZH,
  installFirstAndActivate,
  listHistory,
  newestClip,
  openAdvanced,
  openModelTab,
  OMNIVOICE_SECTIONS_ZH,
  persistedSettings,
  recordObjectUrls,
  sliderState,
  sliders,
  switches,
} from './helpers.ts'

/**
 * The whole chain on the real engine: dev server + mock transport
 * + engine sidecar (ADR 0002). With Higgs TTS 3 (Q4_K) active and the fixture
 * voice 小雅 picked, a generation must come back as the sidecar's audio (a
 * clip longer than the mock's 0.5 s fixture tone), land in the player and
 * the history, and the sidecar's request log must show what the mock sent:
 * the params the panel holds and the on-disk reference clip standing in for
 * the fixture voice's blob. OmniVoice stays on the fixture tone and must
 * still work end to end.
 *
 * The harness (playwright.config.ts) starts the sidecar only when the Q4_K
 * weights are on this machine; otherwise this spec skips.
 */

const TEXT = '这是经引擎侧车由 Higgs TTS 3 克隆小雅声音生成的一条端到端测试语音。'
const OMNIVOICE_TEXT = '这是 OmniVoice 回归测试用 mock transport 生成的一条语音。'
const MODEL_NAMES = ['OmniVoice', 'Higgs TTS 3 (Q4_K)', 'Higgs TTS 3 (Q6_K)', 'Higgs TTS 3 (Q8_0)']
const LICENSE = '仅限研究/非商用（boson-higgs-tts3-research-and-non-commercial-license）'
const SIDECAR = 'http://127.0.0.1:8765'
/** exactly the length of the mock's fixture tone, which is not the sidecar's audio */
const FIXTURE_SECONDS = 0.5

type SidecarEvent = Record<string, unknown>

/** The JSON lines the sidecar prints (`{"event":…}`); cargo's and the engine's
 *  own output goes to stderr and never starts with `{`. */
function sidecarEvents(logPath: string): SidecarEvent[] {
  return readFileSync(logPath, 'utf8')
    .split('\n')
    .filter((line) => line.startsWith('{'))
    .map((line) => JSON.parse(line) as SidecarEvent)
}

test('Higgs TTS 3 (Q4_K) clones a fixture voice through the sidecar; OmniVoice still runs on the fixture', async ({
  page,
}) => {
  test.setTimeout(240_000)
  const { sidecarLog, refWav, refTranscript } = test.info().config.metadata as {
    sidecarLog: string
    refWav: string
    refTranscript: string
  }

  // the harness starts the sidecar only when the Q4_K weights are present
  const health = await fetch(`${SIDECAR}/health`).then(
    (r) => r.json(),
    () => null,
  )
  test.skip(health === null, 'no engine sidecar: the Higgs Q4_K weights are not on this machine')
  expect(health).toMatchObject({ model: 'higgs-v3-tts-q4_k.gguf', sampleRate: 24_000, busy: false })

  const consoleErrors: string[] = []
  const pageErrors: string[] = []
  /** which engine each generation went through, in order */
  const sources: string[] = []
  page.on('console', (m) => {
    if (m.type() === 'error') consoleErrors.push(m.text())
    const via = /\[mock-transport\] generate via (sidecar|fixture)/.exec(m.text())
    if (via) sources.push(via[1])
  })
  page.on('pageerror', (e) => pageErrors.push(e.message))
  await recordObjectUrls(page)

  await page.goto('/')
  await page.waitForLoadState('networkidle')
  await expect(page.locator('.workspace-layout')).toBeVisible()
  await expect(page.locator('.sidebar-nav .nav-badge')).toHaveText(['2', '3'])

  // ---- the model tab lists OmniVoice and the three Higgs quants ----
  const dialog = await openModelTab(page)
  for (const name of MODEL_NAMES) {
    await expect(dialog.getByText(new RegExp(`^${escapeRegExp(name)}`)).first()).toBeVisible()
  }
  await expect(dialog.getByText(LICENSE, { exact: false })).toHaveCount(3)
  await expect(dialog.getByText(`Higgs TTS 3 (Q4_K) · 24 kHz · GGUF 2.8 GB · ${LICENSE}`)).toBeVisible()
  await dialog.locator('.modal-close').click()
  await expect(dialog).toBeHidden()

  // ---- install + activate Q4_K: official defaults, no voice design, edits stick ----
  await installFirstAndActivate(page)
  expect((await persistedSettings(page)).model).toBe('higgs-tts3-q4_k')
  await openAdvanced(page)
  await expect(body(page).locator('.advanced-section')).toHaveText(['采样', '输出长度'])
  expect(await sliderState(page)).toEqual(
    HIGGS_SLIDERS_ZH.map(([label, min, max, now, text]) => ({ label, min, max, now, text })),
  )
  await expect(page.locator('.param-card-title', { hasText: '声音设计（可选）' })).toHaveCount(0)
  await expect(page.locator('#adv-output-lang')).toHaveCount(0)

  // temperature → 0 through the slider; the output cap through the store the
  // slider itself writes to (landing exactly on 100 by clicking a 25–4096
  // track that snaps to multiples of 25 is fragile)
  await dragTo(page, 0, 'min')
  await expect(sliders(page).first()).toHaveAttribute('aria-valuenow', '0')
  await page.evaluate(async (p) => {
    const settings = await import(p)
    const store = settings.useSettings.getState()
    if (!store.settings) throw new Error('settings not loaded')
    store.setGenParams('higgsTts3', { ...store.settings.genParams.higgsTts3, maxNewTokens: 100 })
  }, '/src/stores/settings.ts')
  await expect(sliders(page).nth(2)).toHaveAttribute('aria-valuenow', '100')

  // away to OmniVoice and back: the Higgs values are untouched
  await activateOtherModel(page)
  await expect(body(page).locator('.advanced-section')).toHaveText(OMNIVOICE_SECTIONS_ZH)
  await activateOtherModel(page)
  await expect(body(page).locator('.advanced-section')).toHaveText(['采样', '输出长度'])
  expect(await sliderState(page)).toEqual([
    { label: '温度', min: 0, max: 2, now: 0, text: '0.00' },
    { label: 'Top-K', min: 1, max: 1024, now: 50, text: '50' },
    { label: '最大 token 数', min: 25, max: 4096, now: 100, text: '100' },
  ])
  await expect
    .poll(async () => (await persistedSettings(page)).genParams.higgsTts3)
    .toEqual({ temperature: 0, maxNewTokens: 100 })

  // ---- clone 小雅 through the sidecar ----
  await page.locator('.voice-selector').click()
  await page.locator('.voice-dropdown .voice-option', { hasText: '小雅' }).click()
  await expect(page.locator('.voice-selector .voice-name')).toHaveText('小雅')
  await page.locator('.text-input-panel textarea').fill(TEXT)
  await page.locator('button.generate-btn').click()
  await expect(page.locator('.gen-overlay')).toBeVisible()
  await expect(page.locator('button.generate-btn')).toBeDisabled()
  // the engine takes seconds, not the fixture's ~1 s; the sidecar logs the
  // request line before it starts generating
  await expect
    .poll(() => sidecarEvents(sidecarLog).some((e) => e.event === 'request'), { timeout: 30_000 })
    .toBe(true)
  await expect(page.locator('.player-bar .player-text-preview')).toHaveText(TEXT, { timeout: 120_000 })
  await expect(page.locator('.player-bar .player-done-flag')).toBeVisible()
  await expect(page.locator('.gen-overlay')).toHaveCount(0)
  await expect(page.locator('button.generate-btn')).toBeEnabled()
  await expect(page.locator('.sidebar-nav .nav-badge')).toHaveText(['2', '4'])
  expect(sources).toEqual(['sidecar'])

  // the audio is the sidecar's: a 24 kHz WAV longer than the fixture tone
  const audio = await newestClip(page)
  expect(audio.url).toMatch(/^blob:/)
  expect(audio.riff + audio.wave).toBe('RIFFWAVE')
  expect(audio.sampleRate).toBe(24_000)
  const seconds = audio.dataBytes / 2 / audio.sampleRate
  expect(seconds).toBeGreaterThan(FIXTURE_SECONDS)
  await expect(page.locator('.player-bar .waveform-container svg rect')).not.toHaveCount(0)

  // the entry records what was used
  const [entry] = await listHistory(page)
  expect(entry).toMatchObject({
    text: TEXT,
    model: 'higgs-tts3-q4_k',
    voiceId: 'v-xiaoya',
    voiceName: '小雅',
    genParams: { temperature: 0, topK: 50, maxNewTokens: 100 },
  })
  expect(entry.durationSec).toBeCloseTo(seconds, 2)

  // the sidecar was asked for exactly that, with the on-disk reference clip
  // and its transcript in place of the browser blob
  const events = sidecarEvents(sidecarLog)
  const request = events.findLast((e) => e.event === 'request')
  expect(request).toMatchObject({
    text: TEXT,
    params: { temperature: 0, topK: 50, maxNewTokens: 100 },
    refAudioPath: refWav,
    refTranscript,
    seed: 0,
  })
  const response = events.findLast((e) => e.event === 'response')
  expect(response).toMatchObject({ status: 200 })
  expect(response?.seconds as number).toBeCloseTo(seconds, 2)

  // ---- history lists the entry on top ----
  await page.locator('.sidebar-nav .nav-item').nth(2).click()
  await expect(page.locator('.history-table .table-row')).toHaveCount(4)
  await expect(page.locator('.history-table .table-row .text-preview').first()).toHaveText(TEXT)
  await page.locator('.sidebar-nav .nav-item').nth(0).click()

  // ---- OmniVoice regression: the panel is back, generation stays on the fixture ----
  // (coming back from the history view remounts the workspace with the panel folded)
  await activateOtherModel(page)
  expect((await persistedSettings(page)).model).toBe('omnivoice')
  await openAdvanced(page)
  await expect(body(page).locator('.advanced-section')).toHaveText(OMNIVOICE_SECTIONS_ZH)
  await expect(sliders(page)).toHaveCount(11)
  await expect(switches(page)).toHaveCount(2)
  await expect(page.locator('#adv-duration')).toBeVisible()
  await expect(page.locator('#adv-output-lang')).toBeVisible()
  await expect(page.locator('.param-card-title', { hasText: '声音设计（可选）' })).toBeVisible()

  await page.locator('.text-input-panel textarea').fill(OMNIVOICE_TEXT)
  await page.locator('button.generate-btn').click()
  await expect(page.locator('.player-bar .player-text-preview')).toHaveText(OMNIVOICE_TEXT, { timeout: 20_000 })
  await expect(page.locator('.player-bar .player-done-flag')).toBeVisible()
  await expect(page.locator('.gen-overlay')).toHaveCount(0)
  await expect(page.locator('.sidebar-nav .nav-badge')).toHaveText(['2', '5'])
  expect(sources).toEqual(['sidecar', 'fixture'])
  const fixture = await newestClip(page)
  expect(fixture.sampleRate).toBe(24_000)
  expect(fixture.dataBytes / 2 / fixture.sampleRate).toBeCloseTo(FIXTURE_SECONDS, 1)
  const [latest] = await listHistory(page)
  expect(latest).toMatchObject({ text: OMNIVOICE_TEXT, model: 'omnivoice', voiceId: 'v-xiaoya' })

  // ---- nothing blew up ----
  expect(pageErrors).toEqual([])
  expect(consoleErrors).toEqual([])
})
