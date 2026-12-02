import type { Event, EventCallback, UnlistenFn } from '@tauri-apps/api/event'
import { listen as tauriListen } from '@tauri-apps/api/event'
import type { DownloadEvent, GenProgress, HistoryEntry } from '../types'
import { mockListen } from './mock'
import { isTauriRuntime } from './runtime'

/** Event subscription with the transport switch (ADR 0002): Tauri's event bus
 *  inside the webview, the mock transport's in-browser emitter in a plain
 *  browser — same event names and payload shapes. */
function listen<T>(event: string, cb: EventCallback<T>): Promise<UnlistenFn> {
  if (isTauriRuntime()) return tauriListen<T>(event, cb)
  return mockListen(event, (payload) => cb({ event, id: 0, payload: payload as T } as Event<T>))
}

export function onGenProgress(cb: (p: GenProgress) => void): Promise<UnlistenFn> {
  return listen<GenProgress>('gen://progress', (e) => cb(e.payload))
}

export function onGenLog(cb: (msg: string) => void): Promise<UnlistenFn> {
  return listen<string>('gen://log', (e) => cb(e.payload))
}

export function onGenError(
  cb: (err: { message: string; cancelled: boolean }) => void,
): Promise<UnlistenFn> {
  return listen<{ message: string; cancelled: boolean }>('gen://error', (e) => cb(e.payload))
}

export function onGenDone(cb: (entry: HistoryEntry) => void): Promise<UnlistenFn> {
  return listen<HistoryEntry>('gen://done', (e) => cb(e.payload))
}

export function onModelDownload(cb: (e: DownloadEvent) => void): Promise<UnlistenFn> {
  return listen<DownloadEvent>('model://download', (e) => cb(e.payload))
}

export function onVoiceEncoding(cb: (msg: string) => void): Promise<UnlistenFn> {
  return listen<string>('voice://encoding', (e) => cb(e.payload))
}
