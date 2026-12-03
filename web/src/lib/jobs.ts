// J6-8 업로드 흐름. scripts/serve.py 의 API (POST /api/jobs, GET /api/jobs/<id>) 를 부른다.
import type { LambdaWeights } from '../store/useAppStore'

export type JobState = 'queued' | 'running' | 'done' | 'failed'

export interface StageInfo {
  status: 'skipped' | 'running' | 'ok' | 'failed' | 'off'
  seconds: number | null
}

export interface JobStatus {
  id: string
  status: JobState
  current: string | null
  stages: Record<string, StageInfo>
  mismatches: { stage: string; message: string }[]
  error: string | null
}

export interface JobIndex {
  imageId: string
  sheets: { sheet: number; file: string; print: string | null; zMm: number | null }[]
  base: string | null
  top?: string | null
  sideWall: string | null
  /** 바로 인쇄할 A4 PDF (인쇄 그림 + 절단선, scripts/make_print_ready.py). 못 만들었으면 null */
  printReady?: string | null
}

/** 작업을 돌린 설정 (params.json, scripts/run_pipeline.py 의 run_params). 다시 돌릴 때도 이 모양으로 보낸다 */
export interface RunParams {
  thetaDeg: number
  /** 가림이 있는 두 시트 사이 간격 상한 g* [mm]. 웹 간격 슬라이더는 미리보기 전용이라 다시 돌릴 때는 원래 값을 보낸다 */
  gapMm: number
  /** 시트 수 상한 K. 빈 시트는 빠지므로 실제 장수 (index.json) 는 더 적을 수 있다.
   *  null 이면 파이프라인이 비용이 가장 작은 K 를 골랐다 */
  k: number | null
  /** config 기본값에 곱하는 배율. 1 이 기본값 */
  lambda: LambdaWeights
}

export interface JobParams extends RunParams {
  /** 시트 수 상한 (CFG.max_sheets_by_thickness) */
  maxK: number
}

export const STAGE_LABELS: Record<string, string> = {
  segment: '영역 분할',
  depth: '깊이 추정',
  merge: '영역 병합',
  graph: '가림 관계 그래프',
  cycles: '순환 처리',
  assign: '시트 배정',
  place: '시트 z 배치',
  drawings: '절단 도면',
  print: '인쇄 그림',
  assembly: '탭 · 바닥판',
  validity: '제조 유효성',
  export: '내보내기',
}

export const jobFilesUrl = (id: string) => `/api/jobs/${id}/files`
export const jobZipUrl = (id: string) => `/api/jobs/${id}/download.zip`

async function errorOf(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { error?: string }
    if (body.error) return body.error
  } catch {
    // 본문이 JSON 이 아니면 상태 줄을 쓴다
  }
  return `${res.status} ${res.statusText}`
}

export async function uploadPhoto(file: File): Promise<string> {
  const res = await fetch(`/api/jobs?name=${encodeURIComponent(file.name)}`, {
    method: 'POST',
    body: file,
  })
  if (!res.ok) throw new Error(await errorOf(res))
  return ((await res.json()) as { id: string }).id
}

export async function fetchJob(id: string): Promise<JobStatus> {
  const res = await fetch(`/api/jobs/${id}`)
  if (!res.ok) throw new Error(await errorOf(res))
  return (await res.json()) as JobStatus
}

export async function fetchJobIndex(id: string): Promise<JobIndex> {
  const res = await fetch(`${jobFilesUrl(id)}/index.json`)
  if (!res.ok) throw new Error(await errorOf(res))
  return (await res.json()) as JobIndex
}

/** params.json. 이 기능 전에 돌린 작업에는 없다 (null) */
export async function fetchJobParams(id: string): Promise<JobParams | null> {
  const res = await fetch(`${jobFilesUrl(id)}/params.json`)
  if (res.status === 404) return null
  if (!res.ok) throw new Error(await errorOf(res))
  return (await res.json()) as JobParams
}

/** 같은 사진을 새 설정으로 다시 돌린다. 새 작업 id 를 돌려준다 */
export async function rerunJob(id: string, params: RunParams): Promise<string> {
  const res = await fetch(`/api/jobs/${id}/rerun`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) throw new Error(await errorOf(res))
  return ((await res.json()) as { id: string }).id
}

// 진행 바 위에 띄우는 문장. 단계 이름 대신 사용자가 알아들을 말로 쓴다.
export const STAGE_MESSAGES: Record<string, string> = {
  segment: '사진 속 물체를 찾고 있어요',
  depth: '사진의 깊이를 살피고 있어요',
  merge: '영역을 합치고 있어요',
  graph: '무엇이 앞에 있는지 살피고 있어요',
  cycles: '서로 겹친 부분을 정리하고 있어요',
  assign: '종이 몇 장에 나눌지 정하고 있어요',
  place: '종이 사이 간격을 정하고 있어요',
  drawings: '자를 선을 그리고 있어요',
  print: '인쇄할 그림을 만들고 있어요',
  assembly: '세울 받침을 붙이고 있어요',
  validity: '손으로 자를 수 있는지 확인하고 있어요',
  export: '결과를 정리하고 있어요',
}
