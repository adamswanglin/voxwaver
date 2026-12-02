# Browser dev mode with a mock transport and an engine sidecar for Playwright

The Voxwaver UI is a Tauri webview (WKWebView on macOS) with no browser fallback, so Playwright cannot drive the real app window. Instead, the frontend API layer detects a non-Tauri runtime and routes every command to a mock transport with fixtures, which lets the whole UI run in Chromium via `pnpm dev`; a small engine sidecar (HTTP) is added so the mock can forward `generate` to the real Higgs engine when one is running.

## Considered Options

- **tauri-driver / WebDriver** — a different tool than the team asked for, needs a WebDriver-enabled build, and safaridriver on macOS is flaky.
- **Inject `__TAURI_INTERNALS__` from the test script** — rejected: it couples tests to Tauri's private internals instead of one transport switch point.

## Consequences

- Playwright tests prove UI state flow plus (with the sidecar) real synthesis, but **not** the Tauri command glue (persistence, event forwarding); that path is covered by manual `pnpm tauri dev` smoke checks recorded in the relevant tickets.
- Mock fixtures must be kept in sync with the command list; a missing mock fails loudly rather than silently returning `undefined`.
