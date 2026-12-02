import type { GenParamsMap, ParamSpec } from '../types'

/** A parameter value as the UI holds it: `null` only for a `number` widget
 *  left empty (keep the engine default). */
export type ParamValue = number | boolean | null

export type NumericSpec = Extract<ParamSpec, { type: 'float' | 'int' }>

export interface ParamControl {
  spec: ParamSpec
  value: ParamValue
}

/** Consecutive schema entries sharing a section key, in schema order. */
export interface ParamSection {
  /** i18n key of the section header */
  key: string
  controls: ParamControl[]
}

/** `0.1 + 0.2`-style noise from the step arithmetic. */
const round = (v: number) => Number(v.toPrecision(12))

/** Snap onto the step grid anchored at `min`, then clamp into [min, max]. */
export function clampToSpec(spec: NumericSpec, v: number): number {
  const snapped = spec.min + Math.round((v - spec.min) / spec.step) * spec.step
  return round(Math.min(spec.max, Math.max(spec.min, snapped)))
}

/** Value a control shows for a schema entry given what the settings hold:
 *  missing or wrong-typed entries fall back to the schema default, numbers
 *  are clamped into range (sliders also snap to the step grid). */
export function resolveValue(spec: ParamSpec, stored: unknown): ParamValue {
  if (spec.type === 'bool') return typeof stored === 'boolean' ? stored : spec.default
  const isNum = typeof stored === 'number' && Number.isFinite(stored)
  if (spec.widget === 'number') {
    // empty — or the minimum, which stands for "auto" — keeps the engine default
    if (stored === null || (isNum && stored <= spec.min)) return null
    if (isNum) return round(Math.min(spec.max, Math.max(spec.min, stored)))
    return spec.default > spec.min ? spec.default : null
  }
  return isNum ? clampToSpec(spec, stored) : spec.default
}

/** Every schema id resolved against `stored`; ids the schema no longer
 *  lists are dropped. */
export function normalizeValues(schema: ParamSpec[], stored: GenParamsMap): GenParamsMap {
  const out: GenParamsMap = {}
  for (const spec of schema) out[spec.id] = resolveValue(spec, stored[spec.id])
  return out
}

/** The `generate` payload: normalized values without the `null`s. */
export function toRequestParams(schema: ParamSpec[], stored: GenParamsMap): GenParamsMap {
  const out = normalizeValues(schema, stored)
  for (const id of Object.keys(out)) if (out[id] === null) delete out[id]
  return out
}

/** The control model the panel renders: sections in schema order. */
export function buildControls(schema: ParamSpec[], stored: GenParamsMap): ParamSection[] {
  const sections: ParamSection[] = []
  for (const spec of schema) {
    const last = sections[sections.length - 1]
    const section = last?.key === spec.section ? last : { key: spec.section, controls: [] }
    if (section !== last) sections.push(section)
    section.controls.push({ spec, value: resolveValue(spec, stored[spec.id]) })
  }
  return sections
}

/** Decimals implied by the step grid (0.05 → 2, 1 → 0). */
export function decimalsOf(step: number): number {
  const dot = String(step).indexOf('.')
  return dot < 0 ? 0 : String(step).length - dot - 1
}

export function formatValue(spec: NumericSpec, v: number): string {
  return `${v.toFixed(decimalsOf(spec.step))}${spec.unit ?? ''}`
}
