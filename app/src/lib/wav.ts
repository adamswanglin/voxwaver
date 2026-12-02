/** WAV helpers: encode/inspect PCM16 WAV blobs, decode a wav URL into
 *  downsampled peaks. */

const SAMPLE_RATE = 24_000

/** Canonical 44-byte-header mono PCM16 WAV from float samples ([-1, 1]). */
export function encodeWavPcm16(samples: Float32Array, sampleRate = SAMPLE_RATE): Blob {
  const dataBytes = samples.length * 2
  const buf = new ArrayBuffer(44 + dataBytes)
  const v = new DataView(buf)
  const tag = (o: number, s: string) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i))
  }
  tag(0, 'RIFF')
  v.setUint32(4, 36 + dataBytes, true)
  tag(8, 'WAVE')
  tag(12, 'fmt ')
  v.setUint32(16, 16, true) // fmt chunk size
  v.setUint16(20, 1, true) // PCM
  v.setUint16(22, 1, true) // mono
  v.setUint32(24, sampleRate, true)
  v.setUint32(28, sampleRate * 2, true) // byte rate
  v.setUint16(32, 2, true) // block align
  v.setUint16(34, 16, true) // bits per sample
  tag(36, 'data')
  v.setUint32(40, dataBytes, true)
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    v.setInt16(44 + i * 2, Math.round(s < 0 ? s * 32768 : s * 32767), true)
  }
  return new Blob([buf], { type: 'audio/wav' })
}

/** Sample rate and PCM data length of a RIFF/WAVE blob, walking its chunks
 *  (headers longer than the canonical 44 bytes are fine). */
export async function wavInfo(blob: Blob): Promise<{ sampleRate: number; dataBytes: number }> {
  const buf = await blob.arrayBuffer()
  const v = new DataView(buf)
  const tag = (o: number) => String.fromCharCode(...new Uint8Array(buf, o, 4))
  if (buf.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') {
    throw new Error('not a RIFF/WAVE file')
  }
  let sampleRate = SAMPLE_RATE
  let dataBytes = 0
  let o = 12
  while (o + 8 <= buf.byteLength) {
    const id = tag(o)
    const size = v.getUint32(o + 4, true)
    if (id === 'fmt ') sampleRate = v.getUint32(o + 12, true)
    else if (id === 'data') dataBytes = Math.min(size, buf.byteLength - o - 8)
    o += 8 + size + (size & 1)
  }
  return { sampleRate, dataBytes }
}

/** Duration in seconds of a mono PCM16 WAV blob. */
export async function wavDuration(blob: Blob): Promise<number> {
  const { sampleRate, dataBytes } = await wavInfo(blob)
  return dataBytes / 2 / sampleRate
}

const peaksCache = new Map<string, number[]>()

let audioCtx: AudioContext | null = null

export async function computePeaks(url: string, buckets = 600): Promise<number[]> {
  const cached = peaksCache.get(url)
  if (cached) return cached
  const res = await fetch(url)
  const buf = await res.arrayBuffer()
  audioCtx ??= new AudioContext()
  const audio = await audioCtx.decodeAudioData(buf)
  const data = audio.getChannelData(0)
  const peaks: number[] = []
  const step = Math.floor(data.length / buckets) || 1
  for (let i = 0; i < buckets; i++) {
    let max = 0
    const start = i * step
    for (let j = start; j < start + step && j < data.length; j += 4) {
      const v = Math.abs(data[j])
      if (v > max) max = v
    }
    peaks.push(max)
  }
  // normalize to [0, 1]
  const top = Math.max(...peaks, 0.01)
  const norm = peaks.map((p) => p / top)
  peaksCache.set(url, norm)
  return norm
}
