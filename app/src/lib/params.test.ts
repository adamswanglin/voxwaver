import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { ParamSpec } from '../types'
import {
  buildControls,
  clampToSpec,
  decimalsOf,
  formatValue,
  normalizeValues,
  resolveValue,
  toRequestParams,
} from './params.ts'

const META = { label: 'x.label', hint: 'x.hint' }
const SPEED: ParamSpec = { id: 'speed', type: 'float', min: 0.5, max: 2, step: 0.05, default: 1, section: 'x.speed', ...META }
const DURATION: ParamSpec = {
  id: 'duration', type: 'float', min: 0, max: 300, step: 0.5, default: 0, widget: 'number', section: 'x.speed', ...META,
}
const STEPS: ParamSpec = { id: 'numStep', type: 'int', min: 4, max: 64, step: 1, default: 32, section: 'x.decoding', ...META }
const DENOISE: ParamSpec = { id: 'denoise', type: 'bool', default: true, section: 'x.decoding', ...META }
const SCHEMA = [SPEED, DURATION, STEPS, DENOISE]

test('missing, stale and wrong-typed values fall back to the schema default', () => {
  const v = normalizeValues(SCHEMA, { numStep: 8, stale: 1, denoise: 'yes', speed: 'fast' })
  assert.deepEqual(v, { speed: 1, duration: null, numStep: 8, denoise: true })
  assert.deepEqual(normalizeValues(SCHEMA, {}), { speed: 1, duration: null, numStep: 32, denoise: true })
  assert.deepEqual(normalizeValues([], { speed: 1.5 }), {})
})

test('numbers are clamped to the range and snapped to the step grid', () => {
  assert.equal(clampToSpec(SPEED, 5), 2)
  assert.equal(clampToSpec(SPEED, 0), 0.5)
  assert.equal(clampToSpec(SPEED, 1.03), 1.05)
  assert.equal(clampToSpec(SPEED, 0.7), 0.7)
  assert.equal(clampToSpec(SPEED, 1.1), 1.1)
  assert.equal(clampToSpec(STEPS, 3.6), 4)
  assert.equal(clampToSpec(STEPS, 33.7), 34)
  assert.equal(clampToSpec(STEPS, 100), 64)
  assert.equal(resolveValue(STEPS, '32'), 32)
  assert.equal(resolveValue(STEPS, Number.NaN), 32)
})

test('a number widget keeps the engine default while empty or at its minimum', () => {
  assert.equal(resolveValue(DURATION, undefined), null)
  assert.equal(resolveValue(DURATION, null), null)
  assert.equal(resolveValue(DURATION, 0), null)
  assert.equal(resolveValue(DURATION, -5), null)
  assert.equal(resolveValue(DURATION, 12.3), 12.3)
  assert.equal(resolveValue(DURATION, 1000), 300)
  assert.equal(resolveValue({ ...DURATION, min: 5, default: 30 }, undefined), 30)
  assert.equal(resolveValue({ ...DURATION, min: 5, default: 30 }, null), null)
})

test('the request payload drops nulls but keeps explicit values', () => {
  assert.deepEqual(toRequestParams(SCHEMA, { duration: 20, denoise: false, speed: 3 }), {
    speed: 2,
    duration: 20,
    numStep: 32,
    denoise: false,
  })
  assert.deepEqual(toRequestParams(SCHEMA, {}), { speed: 1, numStep: 32, denoise: true })
})

test('controls are grouped into consecutive sections in schema order', () => {
  const sections = buildControls([...SCHEMA, { ...SPEED, id: 'speed2' }], { speed: 1.2, denoise: false })
  assert.deepEqual(sections.map((s) => s.key), ['x.speed', 'x.decoding', 'x.speed'])
  assert.deepEqual(sections[0].controls.map((c) => c.spec.id), ['speed', 'duration'])
  assert.deepEqual(sections[1].controls.map((c) => c.spec.id), ['numStep', 'denoise'])
  assert.deepEqual(sections[2].controls.map((c) => c.spec.id), ['speed2'])
  assert.deepEqual(sections[0].controls.map((c) => c.value), [1.2, null])
  assert.deepEqual(sections[1].controls.map((c) => c.value), [32, false])
  assert.deepEqual(buildControls([], {}), [])
})

test('formatting follows the step decimals and the unit suffix', () => {
  assert.equal(decimalsOf(0.05), 2)
  assert.equal(decimalsOf(0.5), 1)
  assert.equal(decimalsOf(1), 0)
  assert.equal(formatValue({ ...SPEED, unit: '×' }, 1), '1.00×')
  assert.equal(formatValue({ ...SPEED, unit: 's' }, 0.5), '0.50s')
  assert.equal(formatValue(STEPS, 32), '32')
  assert.equal(formatValue(SPEED, 1.25), '1.25')
})
