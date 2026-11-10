// J6-8 업로드 흐름. scripts/serve.py 의 API (POST /api/jobs, GET /api/jobs/<id>) 를 부른다.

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
  sideWall: string | null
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

export const STAGE_DESCRIPTIONS: Record<string, string> = {
  segment: '사진을 물체 단위 영역으로 나눕니다',
  depth: '각 영역이 얼마나 앞 · 뒤에 있는지 추정합니다',
  merge: '깊이가 비슷한 이웃 영역을 하나로 합칩니다',
  graph: '영역끼리의 앞뒤 가림 관계를 그래프로 만듭니다',
  cycles: '서로를 가리는 순환 관계를 풀어냅니다',
  assign: '영역을 종이 몇 장에 나눠 담을지 정합니다',
  place: '시트 사이 간격 (깊이) 을 정합니다',
  drawings: '시트별로 자를 선을 그립니다',
  print: '시트별로 인쇄할 그림을 만듭니다',
  assembly: '세울 때 필요한 탭과 바닥판을 붙입니다',
  validity: '손으로 자를 수 있는지 검사합니다',
  export: '뷰어가 읽을 파일로 묶습니다',
}
