import { create } from 'zustand'
import {
  fetchJob,
  fetchJobIndex,
  fetchJobParams,
  rerunJob,
  uploadPhoto,
  type JobIndex,
  type JobStatus,
} from '../lib/jobs'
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
  /** 다시 돌리기 요청이 거절됐을 때 (원본 사진 정리 · 대기열 꽉 참). 결과 화면에 띄운다 */
  rerunError: string | null

  submitPhoto: (file: File) => Promise<void>
  /** 지금 결과의 사진을 세부 조절 슬라이더 설정으로 다시 돌린다 */
  rerun: () => Promise<void>
  /** 첫 화면으로 돌아간다. 돌고 있던 폴링도 멈춘다 */
  reset: () => void
  /** 서버 없이 더미 샘플 결과를 본다 */
  showSample: () => void
}

let token = 0 // 새 업로드 · 리셋이 오면 앞선 폴링은 스스로 멈춘다
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

export const useJobStore = create<JobState>((set) => {
  // 작업이 끝날 때까지 폴링한다. 끝나면 결과 파일 · 설정을 읽고 결과 화면으로 간다
  async function follow(id: string, mine: number) {
    while (mine === token) {
      const job = await fetchJob(id)
      if (mine !== token) return
      set({ job })
      if (job.status === 'done') {
        const [jobIndex, params] = await Promise.all([fetchJobIndex(id), fetchJobParams(id)])
        if (mine !== token) return
        const app = useAppStore.getState()
        app.applyJobParams(params, jobIndex.sheets.length) // 슬라이더를 이 결과의 설정에 놓는다
        app.setJobId(id) // 세 뷰가 이 작업의 파일을 읽는다
        set({ jobIndex, phase: 'result' })
        return
      }
      if (job.status === 'failed') {
        set({ error: job.error ?? '파이프라인이 실패했다' })
        return
      }
      await sleep(POLL_MS)
    }
  }

  return {
    phase: 'landing',
    fileName: null,
    job: null,
    jobIndex: null,
    error: null,
    startedAt: null,
    rerunError: null,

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
        rerunError: null,
      })
      try {
        await follow(await uploadPhoto(file), mine)
      } catch (e) {
        // 서버가 준 문장 (예: 대기열이 꽉 찼을 때의 503 error) 을 "Error: " 없이 그대로 보여 준다
        if (mine === token) set({ error: messageOf(e) })
      }
    },

    rerun: async () => {
      const app = useAppStore.getState()
      if (!app.jobId) return
      const mine = ++token
      set({ rerunError: null })
      let id: string
      try {
        id = await rerunJob(app.jobId, app.runParams())
      } catch (e) {
        // 거절되면 (원본 사진 정리 · 대기열 꽉 참) 지금 결과 화면에 남는다
        if (mine === token) set({ rerunError: messageOf(e) })
        return
      }
      if (mine !== token) return
      app.setJobId(null)
      set({ phase: 'running', job: null, jobIndex: null, error: null, startedAt: Date.now() })
      try {
        await follow(id, mine)
      } catch (e) {
        if (mine === token) set({ error: messageOf(e) })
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
        rerunError: null,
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
        rerunError: null,
      })
    },
  }
})
