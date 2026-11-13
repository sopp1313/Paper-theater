import { create } from 'zustand'

// 설계서 6절: 뷰는 그래프 / 3D 씬 / 도면 세 가지.
export type ViewMode = 'graph' | 'scene' | 'plan'

export interface LambdaWeights {
  d: number
  s: number
  c: number
  w: number
}

interface AppState {
  /** 관람 반각 θ, degree 단위. 라디안이 필요하면 lib/units.ts의 degToRad 사용 */
  thetaDeg: number
  /** 시트 수, 1..maxK 범위의 정수. 설계서 3.2 */
  k: number
  /** K 슬라이더 상한. TODO: 예은 Y-작업의 최장 경로 상한 계산기 값으로 교체 */
  maxK: number
  lambda: LambdaWeights
  layerVisibility: Record<string, boolean>
  viewMode: ViewMode
  /** 업로드한 사진의 파이프라인 작업 id. null 이면 더미 샘플을 보여 준다 */
  jobId: string | null

  setThetaDeg: (thetaDeg: number) => void
  setK: (k: number) => void
  setMaxK: (maxK: number) => void
  setLambda: (key: keyof LambdaWeights, value: number) => void
  setLayerVisibility: (layerId: string, visible: boolean) => void
  toggleLayerVisibility: (layerId: string) => void
  setViewMode: (mode: ViewMode) => void
  setJobId: (jobId: string | null) => void
}

export const useAppStore = create<AppState>((set, get) => ({
  thetaDeg: 20,
  k: 1,
  maxK: 20,
  lambda: { d: 1, s: 1, c: 1, w: 1 },
  layerVisibility: {},
  viewMode: 'plan',
  jobId: null,

  setThetaDeg: (thetaDeg) => set({ thetaDeg }),
  setK: (k) => {
    const { maxK } = get()
    set({ k: Math.min(Math.max(Math.round(k), 1), maxK) })
  },
  setMaxK: (maxK) => set((state) => ({ maxK, k: Math.min(state.k, maxK) })),
  setLambda: (key, value) => set((state) => ({ lambda: { ...state.lambda, [key]: value } })),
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
