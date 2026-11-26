import * as d3 from 'd3'
import type { DrawingPart } from './drawing'

// J6-5 도면 뷰의 배치 계산 (mm). 화면 · Paper.js 와 무관한 순수 함수라 따로 둔다.

const GAP_MM = 12
const BASE_COLOR = '#6b7280'
const SIDE_COLOR = '#a16207'

export type LayoutMode = 'overlay' | 'row'

export interface Placed {
  part: DrawingPart
  x: number
  y: number
}

export function partColor(part: DrawingPart): string {
  if (part.kind === 'base' || part.kind === 'top') return BASE_COLOR
  if (part.kind === 'side') return SIDE_COLOR
  return d3.schemeTableau10[(part.sheet ?? 0) % d3.schemeTableau10.length]
}

/** mm 좌표에서 각 도면의 왼쪽 위. 시트는 겹치거나 가로로 나열하고, 바닥판 · 위판 · 옆벽은 그 아래에 둔다. */
export function layoutParts(parts: DrawingPart[], mode: LayoutMode): Placed[] {
  const sheets = parts.filter((p) => p.kind === 'sheet')
  const rest = parts.filter((p) => p.kind !== 'sheet')
  const placed: Placed[] = []
  let x = 0
  for (const part of sheets) {
    placed.push({ part, x: mode === 'row' ? x : 0, y: 0 })
    x += part.widthMm + GAP_MM
  }
  let y =
    (sheets.length ? Math.max(...sheets.map((p) => p.heightMm)) : 0) +
    (sheets.length ? 2 * GAP_MM : 0)
  for (const part of rest) {
    placed.push({ part, x: 0, y })
    y += part.heightMm + GAP_MM
  }
  return placed
}

export function extentOf(placed: Placed[]): { w: number; h: number } {
  return {
    w: Math.max(...placed.map((p) => p.x + p.part.widthMm)),
    h: Math.max(...placed.map((p) => p.y + p.part.heightMm)),
  }
}
