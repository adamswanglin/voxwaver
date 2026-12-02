import { existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, devices } from '@playwright/test'

/**
 * Browser dev mode e2e (ADR 0002).
 *
 * The specs drive the real UI in Chromium against the Vite dev server
 * (`pnpm dev`, strict port 1420); outside Tauri the API layer routes to the
 * mock transport, so the whole app is exercisable headless. Playwright's
 * built-in `webServer` starts and stops the servers itself — no external
 * helper script. Artifacts (traces, failure screenshots/videos) land in
 * `test-results/` and the HTML report in `playwright-report/`; both are
 * gitignored.
 *
 * When the Higgs Q4_K weights are on this machine the engine sidecar
 * (`higgs_serve`) is started as a second server, and the mock
 * hands Higgs generations to it; the sidecar spec reads the sidecar's
 * request log and the reference clip's path from `config.metadata`.
 * Without the weights nothing is started and that spec skips.
 */

const here = fileURLToPath(new URL('.', import.meta.url))
const repo = resolve(here, '..')

const SIDECAR = 'http://127.0.0.1:8765'
/** Not under `outputDir`: Playwright wipes that at the start of every run. */
const SIDECAR_LOG = resolve(tmpdir(), 'voxwaver-higgs_serve.log')

/** The reference clip the sidecar reads for fixture voices (the browser
 *  blobs the fixtures audition with are not files) and what is said in it. */
const REF_WAV = resolve(repo, 'crates/higgs-tts/tests/fixtures/ref_in.wav')
const REF_TRANSCRIPT =
  'Hello there. This is a test of the Higgs text to speech system running locally on this machine.'

const higgsQ4Dir = process.env.HIGGS_TTS3_Q4_K_DIR ?? resolve(repo, '../models/higgs-tts3-q4_k')
const sidecar = existsSync(resolve(higgsQ4Dir, 'higgs-v3-tts-q4_k.gguf'))

export default defineConfig({
  testDir: './e2e',
  outputDir: './test-results',
  fullyParallel: true,
  // retries only in CI: locally a flaky run should be visible, not hidden
  retries: process.env.CI ? 2 : 0,
  reporter: [['list'], ['html', { open: 'never' }]],
  metadata: { sidecarLog: SIDECAR_LOG, refWav: REF_WAV, refTranscript: REF_TRANSCRIPT },
  use: {
    baseURL: 'http://localhost:1420',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'retain-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      // the app window has min-width 1024px (styles/app.css) — give it room
      use: { ...devices['Desktop Chrome'], viewport: { width: 1280, height: 800 } },
    },
  ],
  webServer: [
    {
      command: 'pnpm dev',
      url: 'http://localhost:1420',
      timeout: 60_000,
      // the mock's reference-clip overrides come in through the environment,
      // so a dev server that was not started here must not be reused
      reuseExistingServer: !process.env.CI && !sidecar,
      env: { VITE_MOCK_REF_WAV: REF_WAV, VITE_MOCK_REF_TRANSCRIPT: REF_TRANSCRIPT },
    },
    ...(sidecar
      ? [
          {
            command: `cargo run --release --features metal --example higgs_serve -- --model-dir ${higgsQ4Dir} --port 8765 > ${SIDECAR_LOG} 2>&1`,
            cwd: repo,
            url: `${SIDECAR}/health`,
            // the first run compiles the release build
            timeout: 15 * 60_000,
            reuseExistingServer: false,
            gracefulShutdown: { signal: 'SIGTERM' as const, timeout: 3_000 },
            env: { PATH: `${process.env.HOME}/.cargo/bin:${process.env.PATH ?? ''}` },
          },
        ]
      : []),
  ],
})
