import { expect, type Page } from '@playwright/test'
import type { HistoryEntry, Settings } from '../src/types.js'

/** Shared helpers for the browser dev mode specs (ADR 0002): structural
 *  selectors, the settings dialog, the schema-driven params panel and the
 *  mock's in-page state. Nothing here is a test. */

export const OMNIVOICE_SECTIONS_ZH = ['时长与速度', '解码', '采样', '输出处理', '长文本分块']

/** [aria-label, min, max, now, formatted value] of the Higgs sliders in panel order. */
export const HIGGS_SLIDERS_ZH: [string, number, number, number, string][] = [
  ['温度', 0, 2, 0.8, '0.80'],
  ['Top-K', 1, 1024, 50, '50'],
  ['最大 token 数', 25, 4096, 1024, '1024'],
]

export const body = (page: Page) => page.locator('.advanced-body')
export const sliders = (page: Page) => body(page).locator('[role=slider]')
export const switches = (page: Page) => body(page).locator('[role=switch]')

export const escapeRegExp = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

export async function openAdvanced(page: Page): Promise<void> {
  await page.locator('.advanced-toggle').click()
  await expect(body(page)).toBeVisible()
}

export async function sliderState(page: Page) {
  return sliders(page).evaluateAll((els) =>
    els.map((el) => ({
      label: el.getAttribute('aria-label'),
      min: Number(el.getAttribute('aria-valuemin')),
      max: Number(el.getAttribute('aria-valuemax')),
      now: Number(el.getAttribute('aria-valuenow')),
      text: el.closest('.slider-group')?.querySelector('.slider-value')?.textContent ?? '',
    })),
  )
}

/** Open 设置 → 模型设置 and return the dialog. */
export async function openModelTab(page: Page) {
  await page.locator('.sidebar-footer button.nav-item').click()
  const dialog = page.getByRole('dialog')
  await expect(dialog).toBeVisible()
  await dialog.locator('.settings-tab').nth(1).click()
  return dialog
}

/** Click the installed-but-inactive model's button (there is at most one in
 *  the two-model fixtures) and wait for it to become the active one. */
export async function activateOtherModel(page: Page): Promise<void> {
  const dialog = await openModelTab(page)
  await dialog.locator('button.status-btn.installed').click()
  await expect(dialog.locator('span.status-btn.installed')).toHaveText('当前模型')
  await dialog.locator('.modal-close').click()
  await expect(dialog).toBeHidden()
}

/** Install the first not-installed model (Q4_K in the default fixtures) through
 *  its first install option (the fixtures' download) and activate it. */
export async function installFirstAndActivate(page: Page): Promise<void> {
  const dialog = await openModelTab(page)
  await dialog.locator('.install-option').first().click()
  const activate = dialog.locator('button.status-btn.installed')
  await expect(activate).toHaveText('使用此模型', { timeout: 10_000 })
  await activate.click()
  await expect(dialog.locator('span.status-btn.installed')).toHaveText('当前模型')
  await dialog.locator('.modal-close').click()
  await expect(dialog).toBeHidden()
}

export async function dragTo(page: Page, index: number, edge: 'min' | 'max'): Promise<void> {
  const slider = sliders(page).nth(index)
  const box = await slider.boundingBox()
  if (!box) throw new Error('slider not visible')
  await slider.click({ position: { x: edge === 'max' ? box.width - 2 : 2, y: box.height / 2 } })
}

/** Settings as the mock holds them (the real app's `set_settings` writes the file). */
export async function persistedSettings(page: Page): Promise<Settings> {
  return page.evaluate(async (p) => {
    const mock = await import(p)
    return mock.mockInvoke('get_settings')
  }, '/src/api/mock.ts')
}

/** The mock's history, newest first. */
export async function listHistory(page: Page): Promise<HistoryEntry[]> {
  return page.evaluate(async (p) => {
    const mock = await import(p)
    return mock.mockInvoke('list_history')
  }, '/src/api/mock.ts')
}

/** Record every object URL the page creates, in order, so the generated audio
 *  can be fetched back and inspected (the player's <audio> is off-DOM). */
export async function recordObjectUrls(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const w = window as unknown as { __objectUrls: string[] }
    w.__objectUrls = []
    const createObjectURL = URL.createObjectURL.bind(URL)
    URL.createObjectURL = (obj: Blob | MediaSource) => {
      const url = createObjectURL(obj)
      w.__objectUrls.push(url)
      return url
    }
  })
}

/** Fetch the newest object URL (the last generated clip) and parse its WAV header. */
export async function newestClip(page: Page) {
  return page.evaluate(async () => {
    const urls = (window as unknown as { __objectUrls: string[] }).__objectUrls
    const url = urls[urls.length - 1]
    const buf = await (await fetch(url)).arrayBuffer()
    const v = new DataView(buf)
    const tag = (o: number) => String.fromCharCode(...new Uint8Array(buf, o, 4))
    return {
      url,
      bytes: buf.byteLength,
      riff: tag(0),
      wave: tag(8),
      sampleRate: v.getUint32(24, true),
      dataBytes: v.getUint32(40, true),
    }
  })
}
