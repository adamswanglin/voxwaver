import { convertFileSrc } from '@tauri-apps/api/core'
import { isTauriRuntime } from '../api/runtime'

/** WKWebView's `<audio>` media stack (AVFoundation) refuses resources served
 *  over custom URI schemes (`NotSupportedError: The operation is not
 *  supported.`) even though `fetch()` and `decodeAudioData()` work fine on the
 *  very same `media://` URL — see tauri-apps/tauri#4826. Fetching the bytes
 *  and handing the element a `blob:` URL, which it does support, sidesteps
 *  the whole class of scheme problems. Object URLs are cached per path. */

const objectUrls = new Map<string, string>()
const MAX_CACHED = 16

// ---- browser dev mode (ADR 0002) ----------------------------------------
// Without Tauri there is no `media://` protocol and no file system: the mock
// transport (api/mock.ts) registers every pseudo path it hands out together
// with the in-memory Blob behind it, and `mediaSrc` resolves such a path to
// the blob's direct URL instead. Everything downstream (fetch → blob → object
// URL) is unchanged, so this branch only ever runs outside Tauri.

const browserMedia = new Map<string, { blob: Blob; url: string }>()

/** Register the Blob served for `absPath` in browser mode; returns its URL.
 *  Re-registering a path replaces the previous media and its derived cache. */
export function registerBrowserMedia(absPath: string, blob: Blob): string {
  revokeBrowserMedia(absPath)
  const url = URL.createObjectURL(blob)
  browserMedia.set(absPath, { blob, url })
  return url
}

export function browserMediaBlob(absPath: string): Blob | undefined {
  return browserMedia.get(absPath)?.blob
}

export function browserMediaUrl(absPath: string): string {
  const m = browserMedia.get(absPath)
  if (!m) throw new Error(`browser dev mode: no mock media registered for "${absPath}"`)
  return m.url
}

/** Drop a pseudo path (deleted history entry / voice) and revoke its URLs. */
export function revokeBrowserMedia(absPath: string) {
  const derived = objectUrls.get(absPath)
  if (derived !== undefined) {
    objectUrls.delete(absPath)
    if (derived !== activePlaybackSrc) URL.revokeObjectURL(derived)
  }
  const m = browserMedia.get(absPath)
  if (m) {
    browserMedia.delete(absPath)
    if (m.url !== activePlaybackSrc) URL.revokeObjectURL(m.url)
  }
}

/** URL to `fetch()` an absolute path from: `media://` inside Tauri, the mock's
 *  blob direct link in a plain browser. */
export function mediaSrc(absPath: string): string {
  return isTauriRuntime() ? convertFileSrc(absPath, 'media') : browserMediaUrl(absPath)
}

export async function mediaObjectUrl(absPath: string, fallbackMime = 'audio/wav'): Promise<string> {
  const cached = objectUrls.get(absPath)
  if (cached) return cached

  const res = await fetch(mediaSrc(absPath))
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  const type = res.headers.get('content-type') ?? fallbackMime
  const blob = new Blob([await res.arrayBuffer()], { type })
  const url = URL.createObjectURL(blob)

  // Evict oldest entries, but never the URL the shared <audio> is playing.
  while (objectUrls.size >= MAX_CACHED) {
    const oldest = objectUrls.keys().next().value
    if (oldest === undefined) break
    const stale = objectUrls.get(oldest)!
    objectUrls.delete(oldest)
    if (stale !== activePlaybackSrc) URL.revokeObjectURL(stale)
  }
  objectUrls.set(absPath, url)
  return url
}

/** Set by the player store so eviction never revokes the playing source. */
let activePlaybackSrc: string | null = null

export function setActivePlaybackSrc(url: string | null) {
  activePlaybackSrc = url
}
