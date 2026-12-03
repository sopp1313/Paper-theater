import type { DrawingPart } from './drawing'
import { degToRad } from './units'

// J6-6 3D 뷰 배치. 도면 SVG 의 mm 좌표를 three.js 월드로 옮긴다.
// 월드 단위는 mm. 관람자는 +z 쪽에서 -z 로 본다. 시트 0 이 맨 앞 (z = 0), 뒤 시트일수록 z 가 작다.
// 시트 원점은 가로 중심 · 바닥(y = 0) 이다. 시트 SVG 는 왼쪽 위가 원점이고 y 가 아래로 자란다.

export interface SheetPlacement {
  part: DrawingPart
  /** 월드 z [mm]. zMm 이 없으면 시트 번호 × FALLBACK_GAP_MM */
  z: number
  /** 시트 면의 중심 [x, y, z] */
  center: [number, number, number]
}

/** z 가 없는 입력에서 시트 사이를 벌리는 간격. 파이프라인 z 가 들어오면 쓰이지 않는다. */
export const FALLBACK_GAP_MM = 3.5

/** gapScale: 앞뒤 시트 간격 미리보기 배율 (슬라이더 간격 / 결과를 만든 간격). 1 이면 파이프라인 z 그대로 */
export function placeSheets(parts: DrawingPart[], gapScale = 1): SheetPlacement[] {
  return parts
    .filter((p) => p.kind === 'sheet' && p.sheet !== null)
    .map((part) => {
      const z = -(part.zMm ?? (part.sheet ?? 0) * FALLBACK_GAP_MM) * gapScale
      return { part, z, center: [0, part.heightMm / 2, z] as [number, number, number] }
    })
}

export interface OrbitLimits {
  minAzimuth: number
  maxAzimuth: number
  minPolar: number
  maxPolar: number
}

/**
 * 관람 각도 제한. 정면에서 좌우 ±θ, 위아래 ±θ 안에서만 돌린다 (θ = 관람 반각, 설계서 0-19).
 * OrbitControls 의 polar 는 위(+y)에서 잰 각이라 정면 시선은 π/2 이다.
 */
export function orbitLimits(thetaDeg: number): OrbitLimits {
  const t = degToRad(Math.min(Math.max(thetaDeg, 0), 90))
  return { minAzimuth: -t, maxAzimuth: t, minPolar: Math.PI / 2 - t, maxPolar: Math.PI / 2 + t }
}

/** 장면 전체 (가장 큰 시트 · 가장 뒤 z) 가 θ 시야에 들어오는 카메라 거리 [mm]. fov 는 세로, degree. */
export function cameraDistance(placed: SheetPlacement[], fovDeg: number, aspect: number): number {
  if (placed.length === 0) return 300
  const w = Math.max(...placed.map((p) => p.part.widthMm))
  const h = Math.max(...placed.map((p) => p.part.heightMm))
  const vHalf = degToRad(fovDeg) / 2
  const hHalf = Math.atan(Math.tan(vHalf) * aspect)
  const fit = Math.max(h / 2 / Math.tan(vHalf), w / 2 / Math.tan(hHalf))
  return fit * 1.15
}
