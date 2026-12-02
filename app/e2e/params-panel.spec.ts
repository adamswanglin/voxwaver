import { expect, test } from '@playwright/test'
import {
  activateOtherModel,
  body,
  dragTo,
  HIGGS_SLIDERS_ZH,
  installFirstAndActivate,
  listHistory,
  openAdvanced,
  OMNIVOICE_SECTIONS_ZH,
  persistedSettings,
  sliderState,
  sliders,
  switches,
} from './helpers.ts'

/**
 * Schema-driven params panel (ADR 0003): with OmniVoice active the panel is
 * the same 14 controls as before (11 sliders, 2 switches, the duration input)
 * in the same five sections; `generate` receives the generic params map; the
 * panel follows the active Model Kind and each kind keeps its own values in
 * the settings file.
 */

const OMNIVOICE_SECTIONS_EN = ['Duration & speed', 'Decoding', 'Sampling', 'Output processing', 'Long-text chunking']

/** [aria-label, min, max, now, formatted value] of the sliders in panel order. */
const OMNIVOICE_SLIDERS_ZH: [string, number, number, number, string][] = [
  ['语速', 0.5, 2, 1, '1.00×'],
  ['去掩码步数', 4, 64, 32, '32'],
  ['引导强度', 0, 5, 2, '2.0'],
  ['时间偏移', 0.02, 0.5, 0.1, '0.10'],
  ['位置温度', 0, 10, 5, '5.0'],
  ['Token 温度', 0, 2, 0, '0.00'],
  ['层级惩罚', 0, 10, 5, '5.0'],
  ['静音填充', 0, 0.5, 0.1, '0.10s'],
  ['淡入淡出', 0, 0.5, 0.1, '0.10s'],
  ['分块时长', 5, 30, 15, '15s'],
  ['分块阈值', 10, 60, 30, '30s'],
]

test('OmniVoice shows the same 14 controls, grouped, ranged and formatted as before', async ({ page }) => {
  await page.goto('/')
  await page.waitForLoadState('networkidle')
  await openAdvanced(page)

  await expect(body(page).locator('.advanced-section')).toHaveText(OMNIVOICE_SECTIONS_ZH)
  expect(await sliderState(page)).toEqual(
    OMNIVOICE_SLIDERS_ZH.map(([label, min, max, now, text]) => ({ label, min, max, now, text })),
  )
  expect(await switches(page).evaluateAll((els) => els.map((e) => [e.getAttribute('aria-label'), e.getAttribute('aria-checked')])))
    .toEqual([['降噪标签', 'true'], ['输出后处理', 'true']])
  const duration = page.locator('#adv-duration')
  await expect(duration).toHaveAttribute('type', 'number')
  await expect(duration).toHaveAttribute('min', '0')
  await expect(duration).toHaveAttribute('max', '300')
  await expect(duration).toHaveAttribute('step', '0.5')
  await expect(duration).toHaveValue('')
  // the language tag is OmniVoice's too
  await expect(page.locator('#adv-output-lang')).toHaveValue('自动（跟随文本）')
  // every control carries its hint
  await expect(body(page).locator('.slider-hint')).toHaveCount(15)
})

test('values persist per Model Kind, the panel follows the model, generate sends the params map', async ({ page }) => {
  const pageErrors: string[] = []
  page.on('pageerror', (e) => pageErrors.push(e.message))
  await page.goto('/')
  await page.waitForLoadState('networkidle')
  await openAdvanced(page)

  // speed → max, denoise → off
  await dragTo(page, 0, 'max')
  await expect(sliders(page).first()).toHaveAttribute('aria-valuenow', '2')
  await expect(body(page).locator('.slider-group').first().locator('.slider-value')).toHaveText('2.00×')
  await switches(page).first().click()
  await expect(switches(page).first()).toHaveAttribute('aria-checked', 'false')
  // written with the settings (debounced) under the OmniVoice kind
  await expect
    .poll(async () => (await persistedSettings(page)).genParams.omniVoice)
    .toEqual({ speed: 2, denoise: false })

  // generate sends the generic params map and no legacy overrides
  await page.locator('.text-input-panel textarea').fill('参数面板测试')
  const storePath = '/src/stores/generation.ts'
  await page.evaluate(async (p) => {
    const gen = await import(p)
    gen.useGeneration.setState({
      run: async (req: unknown) => {
        ;(window as unknown as { __lastReq: unknown }).__lastReq = req
        return true
      },
    })
  }, storePath)
  await page.locator('button.generate-btn').click()
  await expect
    .poll(() => page.evaluate(() => (window as unknown as { __lastReq?: unknown }).__lastReq))
    .toEqual({
      text: '参数面板测试',
      voiceId: null,
      instruct: null,
      seed: 0,
      params: {
        speed: 2,
        numStep: 32,
        guidanceScale: 2,
        tShift: 0.1,
        positionTemperature: 5,
        classTemperature: 0,
        layerPenaltyFactor: 5,
        denoise: false,
        postprocessOutput: true,
        padDuration: 0.1,
        fadeDuration: 0.1,
        audioChunkDuration: 15,
        audioChunkThreshold: 30,
      },
    })

  // switch to Higgs TTS 3 (fixture download, then activate): the panel swaps wholesale
  await installFirstAndActivate(page)

  await expect(body(page).locator('.advanced-section')).toHaveText(['采样', '输出长度'])
  expect(await sliderState(page)).toEqual(
    HIGGS_SLIDERS_ZH.map(([label, min, max, now, text]) => ({ label, min, max, now, text })),
  )
  await expect(switches(page)).toHaveCount(0)
  await expect(page.locator('#adv-duration')).toHaveCount(0)
  await expect(page.locator('#adv-output-lang')).toHaveCount(0)

  // a Higgs value is stored under its own kind
  await dragTo(page, 0, 'min')
  await expect(sliders(page).first()).toHaveAttribute('aria-valuenow', '0')
  await expect
    .poll(async () => (await persistedSettings(page)).genParams.higgsTts3)
    .toEqual({ temperature: 0 })

  // back to OmniVoice: its values are intact
  await activateOtherModel(page)
  await expect(body(page).locator('.advanced-section')).toHaveText(OMNIVOICE_SECTIONS_ZH)
  await expect(sliders(page).first()).toHaveAttribute('aria-valuenow', '2')
  await expect(switches(page).first()).toHaveAttribute('aria-checked', 'false')
  await expect(page.locator('#adv-output-lang')).toBeVisible()
  expect(await persistedSettings(page)).toMatchObject({
    genParams: { omniVoice: { speed: 2, denoise: false }, higgsTts3: { temperature: 0 } },
  })

  // reset restores the schema defaults
  await body(page).locator('.advanced-reset').click()
  await expect(sliders(page).first()).toHaveAttribute('aria-valuenow', '1')
  await expect(switches(page).first()).toHaveAttribute('aria-checked', 'true')
  await expect.poll(async () => (await persistedSettings(page)).genParams.omniVoice).toEqual({})

  expect(pageErrors).toEqual([])
})

test('voice design is OmniVoice-only; history entries record the model and the params sent', async ({ page }) => {
  await page.goto('/')
  await page.waitForLoadState('networkidle')
  const designCard = page.locator('.param-card-title', { hasText: '声音设计（可选）' })
  await expect(designCard).toBeVisible()

  // a generation lands in the history with its model and the params it used
  await page.locator('.text-input-panel textarea').fill('历史记录测试')
  await page.locator('button.generate-btn').click()
  await expect(page.locator('.gen-overlay')).toBeVisible()
  await expect(page.locator('.gen-overlay')).toHaveCount(0, { timeout: 20_000 })
  await expect.poll(async () => (await listHistory(page))[0]).toMatchObject({
    text: '历史记录测试',
    model: 'omnivoice',
    genParams: {
      speed: 1, numStep: 32, guidanceScale: 2, tShift: 0.1, positionTemperature: 5,
      classTemperature: 0, layerPenaltyFactor: 5, denoise: true, postprocessOutput: true,
      padDuration: 0.1, fadeDuration: 0.1, audioChunkDuration: 15, audioChunkThreshold: 30,
    },
  })

  // OmniVoice turns the picked speaker attributes into the instruct
  await page.locator('select[aria-label="性别"]').selectOption('female')
  await page.locator('select[aria-label="音调"]').selectOption('high')
  const storePath = '/src/stores/generation.ts'
  await page.evaluate(async (p) => {
    const gen = await import(p)
    gen.useGeneration.setState({
      run: async (req: unknown) => {
        ;(window as unknown as { __lastReq: unknown }).__lastReq = req
        return true
      },
    })
  }, storePath)
  await page.locator('button.generate-btn').click()
  const lastReq = () => page.evaluate(() => (window as unknown as { __lastReq?: unknown }).__lastReq)
  await expect.poll(lastReq).toMatchObject({ instruct: '女，高音调' })

  // Higgs TTS 3 clones the voice alone: no design card, no instruct, its own params
  await installFirstAndActivate(page)
  await expect(designCard).toHaveCount(0)
  await page.locator('button.generate-btn').click()
  await expect.poll(lastReq).toEqual({
    text: '历史记录测试',
    voiceId: null,
    instruct: null,
    seed: 0,
    params: { temperature: 0.8, topK: 50, maxNewTokens: 1024 },
  })
})

test('labels follow the UI language', async ({ page }) => {
  await page.goto('/')
  await page.waitForLoadState('networkidle')
  await page.locator('.sidebar-footer button.nav-item').click()
  const dialog = page.getByRole('dialog')
  await dialog.locator('select').first().selectOption('en')
  await dialog.locator('.modal-close').click()
  await expect(dialog).toBeHidden()

  await openAdvanced(page)
  await expect(body(page).locator('.advanced-section')).toHaveText(OMNIVOICE_SECTIONS_EN)
  expect((await sliderState(page)).map((s) => s.label)).toEqual([
    'Speaking rate', 'Unmasking steps', 'Guidance scale', 'Time shift', 'Position temperature',
    'Token temperature', 'Layer penalty', 'Silence padding', 'Fade in/out', 'Chunk duration', 'Chunk threshold',
  ])
  expect(await switches(page).evaluateAll((els) => els.map((e) => e.getAttribute('aria-label')))).toEqual([
    'Denoise tag',
    'Post-process output',
  ])
  await expect(page.locator('label[for=adv-duration]')).toHaveText('Fixed duration (seconds)')
})
