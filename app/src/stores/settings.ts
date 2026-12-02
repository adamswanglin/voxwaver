import type {
  DeviceProbe,
  EngineStatus,
  GenParamsMap,
  ModelKind,
  ModelStatus,
  Settings,
} from '../types'
import {
  apiCancelDownload,
  apiDeleteModel,
  apiDownloadModel,
  apiGetEngineStatus,
  apiGetSettings,
  apiImportLocalModel,
  apiListModelStatus,
  apiProbeDevices,
  apiSetSettings,
} from '../api'
import { onModelDownload } from '../api/events'
import i18n, { applyLanguage } from '../i18n'
import { create } from 'zustand'
import { toast } from './toast'

interface DownloadState {
  model: string
  file: string
  fileIndex: number
  fileCount: number
  downloaded: number
  total: number
  speedBps: number
}

interface SettingsStore {
  settings: Settings | null
  /** schema + kind of the active engine (drives the workspace params panel) */
  engineStatus: EngineStatus | null
  modelStatuses: ModelStatus[]
  devices: DeviceProbe | null
  download: DownloadState | null
  load: () => Promise<void>
  save: (s: Settings) => Promise<void>
  /** Replace the stored values of one Model Kind; kept in memory at once and
   *  written to the settings file a moment later (slider drags coalesce). */
  setGenParams: (kind: ModelKind, values: GenParamsMap) => void
  /** switch the active engine (applies on next generation) */
  activate: (model: string) => Promise<void>
  importLocal: (model: string) => Promise<void>
  downloadModel: (model: string, source: 'hf' | 'modelscope') => Promise<void>
  cancelDownload: () => void
  deleteModel: (model: string) => Promise<void>
  /** status of the currently active model (convenience selector) */
  activeStatus: () => ModelStatus | null
}

let genParamsTimer: ReturnType<typeof setTimeout> | undefined

export const useSettings = create<SettingsStore>((set, get) => ({
  settings: null,
  engineStatus: null,
  modelStatuses: [],
  devices: null,
  download: null,

  load: async () => {
    const [settings, engineStatus, modelStatuses, devices] = await Promise.all([
      apiGetSettings(),
      apiGetEngineStatus(),
      apiListModelStatus(),
      apiProbeDevices(),
    ])
    // legacy value from earlier builds
    if (settings.language === 'zh-CN') settings.language = 'zh'
    applyLanguage(settings.language)
    set({ settings, engineStatus, modelStatuses, devices })
  },

  save: async (s) => {
    await apiSetSettings(s)
    if (s.language !== get().settings?.language) applyLanguage(s.language)
    set({ settings: s })
    const [engineStatus, modelStatuses] = await Promise.all([apiGetEngineStatus(), apiListModelStatus()])
    set({ engineStatus, modelStatuses })
  },

  setGenParams: (kind, values) => {
    const s = get().settings
    if (!s) return
    const next = { ...s, genParams: { ...s.genParams, [kind]: values } }
    set({ settings: next })
    clearTimeout(genParamsTimer)
    // persist whatever is current by then (a `save` in between wins)
    genParamsTimer = setTimeout(() => {
      const s = get().settings
      if (s) apiSetSettings(s).catch((e) => toast.error(String(e)))
    }, 300)
  },

  activate: async (model) => {
    const s = get().settings
    if (!s || s.model === model) return
    await get().save({ ...s, model })
    toast.info(i18n.t('toasts.modelSwitched'))
  },

  importLocal: async (model) => {
    try {
      const path = await apiImportLocalModel(model)
      if (path) {
        toast.success(i18n.t('toasts.modelImported', { path }))
        await get().load()
      }
    } catch (e) {
      toast.error(String(e))
    }
  },

  downloadModel: async (model, source) => {
    try {
      await apiDownloadModel(model, source)
      set({ download: null })
      toast.success(i18n.t('toasts.downloadDone'))
      await get().load()
    } catch (e) {
      set({ download: null })
      const msg = String(e)
      if (!msg.toLowerCase().includes('cancelled')) toast.error(i18n.t('toasts.downloadFail', { msg }))
      await get().load()
    }
  },

  cancelDownload: () => {
    apiCancelDownload().catch(() => {})
  },

  deleteModel: async (model) => {
    try {
      await apiDeleteModel(model)
      toast.info(i18n.t('toasts.modelDeleted'))
      await get().load()
    } catch (e) {
      toast.error(String(e))
    }
  },

  activeStatus: () => {
    const s = get()
    return s.modelStatuses.find((m) => m.active) ?? null
  },
}))

// live download progress -> store
let wired = false
export function wireDownloadEvents() {
  if (wired) return
  wired = true
  onModelDownload((e) => {
    useSettings.setState({ download: { ...e } })
  })
}
