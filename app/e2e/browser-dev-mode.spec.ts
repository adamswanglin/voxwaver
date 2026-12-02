import { expect, test } from '@playwright/test'
import { escapeRegExp, newestClip, recordObjectUrls } from './helpers.ts'

/**
 * Smoke test for browser dev mode (ADR 0002): the page loads in a
 * plain Chromium with the mock transport, the settings model tab lists the
 * fixture models, and a workspace generation ends up as a history entry whose
 * audio is a real WAV served through a blob: URL.
 *
 * Selectors are structural (CSS classes / roles) rather than translated
 * strings, so the spec survives UI-language changes; the only text asserted
 * is the model display names (data, not i18n) and the text we typed ourselves.
 */

const TEXT = '这是浏览器开发模式下由 mock transport 生成的一条冒烟测试语音。'
const MODEL_NAMES = ['OmniVoice', 'Higgs TTS 3 (Q4_K)', 'Higgs TTS 3 (Q6_K)', 'Higgs TTS 3 (Q8_0)']

/** The sidecar probe's connection refusal is expected when no engine sidecar
 *  (`higgs_serve`) is running; everything else in the console must be clean. */
const TOLERATED_CONSOLE_ERRORS = /127\.0\.0\.1:8765|ERR_CONNECTION_REFUSED|no mock for command/

test.describe('browser dev mode (mock transport)', () => {
  test.beforeEach(async ({ page }) => {
    await recordObjectUrls(page)
  })

  test('a picked voice can be dropped again: the dropdown offers an explicit no-voice entry', async ({ page }) => {
    await page.goto('/')
    await page.waitForLoadState('networkidle')

    const selector = page.locator('.voice-selector .voice-name')
    const options = page.locator('.voice-dropdown .voice-option')
    const noVoice = options.filter({ hasText: '不使用克隆声音' })
    await expect(selector).toHaveText('未选择音色')

    // nothing picked: the no-voice entry is the selected one, ahead of the voices
    await page.locator('.voice-selector').click()
    await expect(options.first()).toHaveText(/不使用克隆声音/)
    await expect(noVoice).toHaveClass(/selected/)
    await options.filter({ hasText: '小雅' }).click()
    await expect(selector).toHaveText('小雅')

    // back to no voice through the explicit entry; the picked voice no longer is
    await page.locator('.voice-selector').click()
    await expect(noVoice).not.toHaveClass(/selected/)
    await noVoice.click()
    await expect(selector).toHaveText('未选择音色')
    await page.locator('.voice-selector').click()
    await expect(noVoice).toHaveClass(/selected/)
    await expect(options.filter({ hasText: '小雅' })).not.toHaveClass(/selected/)

    // and a generation then goes out without a voice
    await page.locator('.voice-selector').click() // close the dropdown
    await page.locator('.text-input-panel textarea').fill('不选声音')
    await page.evaluate(async (p) => {
      const gen = await import(p)
      gen.useGeneration.setState({
        run: async (req: unknown) => {
          ;(window as unknown as { __lastReq: unknown }).__lastReq = req
          return true
        },
      })
    }, '/src/stores/generation.ts')
    await page.locator('button.generate-btn').click()
    await expect
      .poll(() => page.evaluate(() => (window as unknown as { __lastReq?: { voiceId: unknown } }).__lastReq?.voiceId))
      .toBeNull()
  })

  test('renders the UI from fixtures and generates a blob-backed audio', async ({ page }) => {
    const consoleErrors: string[] = []
    const pageErrors: string[] = []
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text())
    })
    page.on('pageerror', (e) => pageErrors.push(e.message))

    await page.goto('/')
    await page.waitForLoadState('networkidle')

    // ---- workspace renders with fixture data ----
    await expect(page.locator('.workspace-layout')).toBeVisible()
    const textarea = page.locator('.text-input-panel textarea')
    await expect(textarea).toBeVisible()
    await expect(page.locator('button.generate-btn')).toBeEnabled()
    // sidebar badges: 2 fixture voices, 3 fixture history entries
    await expect(page.locator('.sidebar-nav .nav-badge')).toHaveText(['2', '3'])
    // fixture audio was registered as blob URLs (3 history wavs + 1 voice sample)
    const initialUrls = await page.evaluate(() => (window as unknown as { __objectUrls: string[] }).__objectUrls)
    expect(initialUrls.length).toBeGreaterThanOrEqual(4)
    expect(initialUrls.every((u) => u.startsWith('blob:'))).toBe(true)

    // ---- every registered command has a mock; unknown commands fail loudly ----
    // (the module URL is Vite's dev-server path to app/src/api/mock.ts)
    const audit = await page.evaluate(async () => {
      const modulePath = '/src/api/mock.ts'
      const mock = await import(modulePath)
      const missing: string[] = (mock.COMMANDS as string[]).filter((c) => !mock.hasMock(c))
      let unknownError = ''
      try {
        await mock.mockInvoke('__not_a_command__')
      } catch (e) {
        unknownError = String((e as Error)?.message ?? e)
      }
      return { count: mock.COMMANDS.length as number, missing, unknownError }
    })
    expect(audit.count).toBeGreaterThanOrEqual(20)
    expect(audit.missing).toEqual([])
    expect(audit.unknownError).toContain('__not_a_command__')

    // ---- settings → model tab lists the 4 fixture models ----
    await page.locator('.sidebar-footer button.nav-item').click()
    const dialog = page.getByRole('dialog')
    await expect(dialog).toBeVisible()
    await dialog.locator('.settings-tab').nth(1).click()
    // the active card's name cell also holds the "in use" badge, so match the
    // card title by prefix rather than exact text (the Higgs description line
    // starts with the display name too, hence .first())
    for (const name of MODEL_NAMES) {
      await expect(dialog.getByText(new RegExp(`^${escapeRegExp(name)}`)).first()).toBeVisible()
    }
    await expect(dialog.locator('.status-btn')).toHaveCount(4)
    // OmniVoice is the active, installed model; the three Higgs entries are not installed
    await expect(dialog.locator('.status-btn.installed')).toHaveCount(1)
    await expect(dialog.locator('.install-option')).toHaveCount(6)
    // each Higgs card shows its size and the research-only license line; the
    // OmniVoice card keeps its localized line
    const license = '仅限研究/非商用（boson-higgs-tts3-research-and-non-commercial-license）'
    await expect(dialog.getByText(license, { exact: false })).toHaveCount(3)
    await expect(dialog.getByText(`Higgs TTS 3 (Q4_K) · 24 kHz · GGUF 2.8 GB · ${license}`)).toBeVisible()
    await expect(dialog.getByText(`Higgs TTS 3 (Q8_0) · 24 kHz · GGUF 5.1 GB · ${license}`)).toBeVisible()
    await expect(dialog.getByText('Qwen3 迭代解码 · 24 kHz · 支持克隆与风格指令 · ~3.3 GB')).toBeVisible()
    await dialog.locator('.modal-close').click()
    await expect(dialog).toBeHidden()

    // ---- generate ----
    await textarea.fill(TEXT)
    await page.locator('button.generate-btn').click()
    // the mock streams a progress sequence; the overlay is up while it runs
    await expect(page.locator('.gen-overlay')).toBeVisible()
    await expect(page.locator('button.generate-btn')).toBeDisabled()
    // done: the player bar picks up the new entry
    await expect(page.locator('.player-bar .player-text-preview')).toHaveText(TEXT, { timeout: 20_000 })
    await expect(page.locator('.player-bar .player-done-flag')).toBeVisible()
    await expect(page.locator('.gen-overlay')).toHaveCount(0)
    await expect(page.locator('button.generate-btn')).toBeEnabled()
    await expect(page.locator('.sidebar-nav .nav-badge')).toHaveText(['2', '4'])

    // ---- the audio is a real WAV exposed as a blob: URL ----
    const audio = await newestClip(page)
    expect(audio.url).toMatch(/^blob:/)
    expect(audio.riff + audio.wave).toBe('RIFFWAVE')
    expect(audio.sampleRate).toBe(24_000)
    // fixture tone: ~0.5 s of mono PCM16
    expect(audio.dataBytes / 2 / audio.sampleRate).toBeCloseTo(0.5, 1)
    // the waveform was decoded from that blob
    await expect(page.locator('.player-bar .waveform-container svg rect')).not.toHaveCount(0)

    // ---- history lists the new entry on top ----
    await page.locator('.sidebar-nav .nav-item').nth(2).click()
    await expect(page.locator('.history-table .table-row')).toHaveCount(4)
    await expect(page.locator('.history-table .table-row .text-preview').first()).toHaveText(TEXT)

    // ---- nothing else blew up ----
    expect(pageErrors).toEqual([])
    expect(consoleErrors.filter((m) => !TOLERATED_CONSOLE_ERRORS.test(m))).toEqual([])
  })
})
