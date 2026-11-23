import { create } from 'zustand'
import { fetchJob, fetchJobIndex, uploadPhoto, type JobIndex, type JobStatus } from '../lib/jobs'
import { useAppStore } from './useAppStore'

// J6-8 업로드 → 파이프라인 → 결과 흐름의 단계.
//   landing  사진 올리기 전 첫 화면
//   running  서버에서 run_pipeline 이 도는 중 (진행 화면)
//   result   끝났다 — 도면 · 3D · 그래프 뷰
export type Phase = 'landing' | 'running' | 'result'

const POLL_MS = 1000

interface JobState {
  phase: Phase
  fileName: string | null
  job: JobStatus | null
  jobIndex: JobIndex | null
  error: string | null
  /** 업로드를 시작한 시각 (ms). 진행 화면의 경과 시간 */
  startedAt: number | null

  submitPhoto: (file: File) => Promise<void>
  /** 첫 화면으로 돌아간다. 돌고 있던 폴링도 멈춘다 */
  reset: () => void
  /** 서버 없이 더미 샘플 결과를 본다 */
  showSample: () => void
}

let token = 0 // 새 업로드 · 리셋이 오면 앞선 폴링은 스스로 멈춘다
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

export const useJobStore = create<JobState>((set) => ({
  phase: 'landing',
  fileName: null,
  job: null,
  jobIndex: null,
  error: null,
  startedAt: null,

  submitPhoto: async (file) => {
    const mine = ++token
    useAppStore.getState().setJobId(null)
    set({
      phase: 'running',
      fileName: file.name,
      job: null,
      jobIndex: null,
      error: null,
      startedAt: Date.now(),
    })
    try {
      const id = await uploadPhoto(file)
      while (mine === token) {
        const job = await fetchJob(id)
        if (mine !== token) return
        set({ job })
        if (job.status === 'done') {
          const jobIndex = await fetchJobIndex(id)
          if (mine !== token) return
          useAppStore.getState().setJobId(id) // 세 뷰가 이 작업의 파일을 읽는다
          set({ jobIndex, phase: 'result' })
          return
        }
        if (job.status === 'failed') {
          set({ error: job.error ?? '파이프라인이 실패했다' })
          return
        }
        await sleep(POLL_MS)
      }
    } catch (e) {
      // 서버가 준 문장 (예: 대기열이 꽉 찼을 때의 503 error) 을 "Error: " 없이 그대로 보여 준다
      if (mine === token) set({ error: e instanceof Error ? e.message : String(e) })
    }
  },

  reset: () => {
    token++
    useAppStore.getState().setJobId(null)
    set({
      phase: 'landing',
      fileName: null,
      job: null,
      jobIndex: null,
      error: null,
      startedAt: null,
    })
  },

  showSample: () => {
    token++
    useAppStore.getState().setJobId(null)
    set({
      phase: 'result',
      fileName: null,
      job: null,
      jobIndex: null,
      error: null,
      startedAt: null,
    })
  },
}))
