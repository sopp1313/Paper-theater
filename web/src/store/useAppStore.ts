import { create } from 'zustand'
import type { JobParams, RunParams } from '../lib/jobs'

// 설계서 6절: 뷰는 그래프 / 3D 씬 / 도면 세 가지.
export type ViewMode = 'graph' | 'scene' | 'plan'

export interface LambdaWeights {
  d: number
  s: number
  c: number
  w: number
}

// params.json 이 없을 때 (이 기능 전 작업 · 더미 샘플) 의 설정. config.py 기본값과 같다
const DEFAULT_PARAMS: JobParams = {
  thetaDeg: 20,
  gapMm: 7,
  k: null,
  maxK: 17, // CFG.max_sheets_by_thickness = T_mm // g_min_mm + 1
  lambda: { d: 1, s: 1, c: 1, w: 1 },
}

interface AppState {
  /** 관람 반각 θ, degree 단위. 라디안이 필요하면 lib/units.ts의 degToRad 사용 */
  thetaDeg: number
  /** 가림이 있는 두 시트 사이 간격 상한 g* [mm] */
  gapMm: number
  /** 시트 수, 1..maxK 범위의 정수. 설계서 3.2 */
  k: number
  /** K 슬라이더 상한 (params.json 의 maxK) */
  maxK: number
  lambda: LambdaWeights
  /** 지금 결과를 만든 설정과 그때의 장수. 슬라이더가 여기서 바뀌었는지 본다 */
  baseline: { params: RunParams; k: number } | null
  layerVisibility: Record<string, boolean>
  viewMode: ViewMode
  /** 업로드한 사진의 파이프라인 작업 id. null 이면 더미 샘플을 보여 준다 */
  jobId: string | null

  setThetaDeg: (thetaDeg: number) => void
  setGapMm: (gapMm: number) => void
  setK: (k: number) => void
  setMaxK: (maxK: number) => void
  setLambda: (key: keyof LambdaWeights, value: number) => void
  /** 결과를 열 때 슬라이더를 그 결과의 설정에 놓는다. nSheets 는 실제 장수 (index.json) */
  applyJobParams: (params: JobParams | null, nSheets: number) => void
  /** 슬라이더 값 → 다시 돌릴 설정. 장수를 안 건드렸고 원래 자동이었으면 계속 자동 (k = null) */
  runParams: () => RunParams
  setLayerVisibility: (layerId: string, visible: boolean) => void
  toggleLayerVisibility: (layerId: string) => void
  setViewMode: (mode: ViewMode) => void
  setJobId: (jobId: string | null) => void
}

export const useAppStore = create<AppState>((set, get) => ({
  thetaDeg: DEFAULT_PARAMS.thetaDeg,
  gapMm: DEFAULT_PARAMS.gapMm,
  k: 1,
  maxK: DEFAULT_PARAMS.maxK,
  lambda: DEFAULT_PARAMS.lambda,
  baseline: null,
  layerVisibility: {},
  viewMode: 'plan',
  jobId: null,

  setThetaDeg: (thetaDeg) => set({ thetaDeg }),
  setGapMm: (gapMm) => set({ gapMm }),
  setK: (k) => {
    const { maxK } = get()
    set({ k: Math.min(Math.max(Math.round(k), 1), maxK) })
  },
  setMaxK: (maxK) => set((state) => ({ maxK, k: Math.min(state.k, maxK) })),
  setLambda: (key, value) => set((state) => ({ lambda: { ...state.lambda, [key]: value } })),
  applyJobParams: (params, nSheets) => {
    const { maxK, ...p } = params ?? DEFAULT_PARAMS
    const k = Math.min(Math.max(p.k ?? nSheets, 1), maxK)
    set({ ...p, k, maxK, lambda: { ...p.lambda }, baseline: { params: p, k } })
  },
  runParams: () => {
    const { thetaDeg, gapMm, k, lambda, baseline } = get()
    const auto = baseline !== null && baseline.params.k === null && k === baseline.k
    return { thetaDeg, gapMm, k: auto ? null : k, lambda: { ...lambda } }
  },
  setLayerVisibility: (layerId, visible) =>
    set((state) => ({
      layerVisibility: { ...state.layerVisibility, [layerId]: visible },
    })),
  toggleLayerVisibility: (layerId) =>
    set((state) => ({
      layerVisibility: {
        ...state.layerVisibility,
        [layerId]: !state.layerVisibility[layerId],
      },
    })),
  setViewMode: (viewMode) => set({ viewMode }),
  setJobId: (jobId) => set({ jobId }),
}))
