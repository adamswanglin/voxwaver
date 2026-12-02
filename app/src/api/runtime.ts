/**
 * Runtime detection for the browser dev mode transport switch (ADR 0002).
 *
 * Inside the Tauri webview the Tauri injection script defines
 * `window.__TAURI_INTERNALS__` before any app code runs — it is exactly the
 * object `invoke()` / `convertFileSrc()` / `listen()` need. A plain browser
 * tab (`pnpm dev`, Playwright) has none, so its presence is the one check
 * that decides whether the real backend can be reached. Evaluated per call
 * (cheap) so nothing is captured at module-evaluation time.
 */
export function isTauriRuntime(): boolean {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window
}
