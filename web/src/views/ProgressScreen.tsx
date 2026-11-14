import { useEffect, useState } from 'react'
import { STAGE_LABELS, STAGE_MESSAGES, type StageInfo } from '../lib/jobs'
import { useJobStore } from '../store/useJobStore'
import { Logo } from './Logo'

function stagesOf(stages: Record<string, StageInfo> | undefined): [string, StageInfo][] {
  return stages
    ? Object.entries(stages).filter(([, r]) => r.status !== 'off') // 끈 단계 (--no-print) 는 숨긴다
    : Object.keys(STAGE_LABELS).map((k) => [k, { status: 'skipped', seconds: null }])
}

function formatElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
  return s >= 60 ? `${Math.floor(s / 60)}분 ${s % 60}초` : `${s}초`
}

function SheetStack() {
  const sheets = [
    { label: '시트 3', x: 120, y: 40, c: 'fill-sheet-2' },
    { label: '시트 2', x: 60, y: 20, c: 'fill-sheet-1' },
    { label: '시트 1', x: 0, y: 0, c: 'fill-sheet-0' },
  ]
  return (
    <svg viewBox="0 0 520 220" className="w-full max-w-[520px]" aria-hidden="true">
      <defs>
        <filter id="sheet-shadow" x="-10%" y="-10%" width="120%" height="130%">
          <feDropShadow dx="0" dy="6" stdDeviation="7" floodColor="#2a211b" floodOpacity="0.16" />
        </filter>
      </defs>
      {sheets.map((s, i) => (
        <g key={s.label} className="[&_text]:fill-ink">
          <rect
            x={s.x + 40}
            y={s.y}
            width="300"
            height="170"
            rx="14"
            className={s.c}
            filter="url(#sheet-shadow)"
          >
            {i === 2 && (
              <animate attributeName="y" values="0;-6;0" dur="2.4s" repeatCount="indefinite" />
            )}
          </rect>
          <text x={s.x + 56} y={s.y + 28} fontSize="13">
            {s.label}
          </text>
        </g>
      ))}
    </svg>
  )
}

// 진행 화면 — 단계 이름은 숨기고, 진행 바와 그 위의 쉬운 문장 하나로만 알린다.
export function ProgressScreen() {
  const { job, fileName, error, startedAt, reset } = useJobStore()
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (error) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [error])

  const stages = stagesOf(job?.stages)
  const doneCount = stages.filter(([, r]) => r.status === 'ok').length
  const total = stages.length
  const percent = total ? Math.round((doneCount / total) * 100) : 0
  const current = stages.find(([, r]) => r.status === 'running' || r.status === 'failed')?.[0]
  const message = current
    ? (STAGE_MESSAGES[current] ?? '사진을 종이로 옮기고 있어요')
    : '곧 시작할게요'

  return (
    <main className="mx-auto flex min-h-screen max-w-[1440px] flex-col gap-8 px-16 pt-10 pb-16">
      <Logo />
      <div className="flex flex-col gap-2">
        <h1 className="text-4xl font-bold tracking-[-0.01em]">
          {error ? '문제가 생겼어요' : '기억을 종이로 옮기는 중이에요'}
        </h1>
        <p className="text-[15px] text-muted">
          {fileName ?? '사진'} · 한 장에 3~5분 걸려요. 이 창을 닫지 마세요.
        </p>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-4 rounded-2xl border border-accent bg-accent-soft px-6 py-4 text-accent"
        >
          <span className="text-[15px] font-medium">{error}</span>
          <button
            type="button"
            onClick={reset}
            className="cursor-pointer rounded-full border border-accent px-4 py-1.5 text-sm font-medium hover:bg-accent hover:text-surface"
          >
            처음으로
          </button>
        </div>
      )}

      <section className="mx-auto flex w-full max-w-[800px] flex-1 flex-col items-center justify-center gap-10 rounded-[28px] border border-line bg-surface p-10 shadow-card">
        <SheetStack />
        <div className="flex w-full flex-col gap-3">
          <div className="flex items-end justify-between gap-4">
            <p aria-live="polite" className="text-2xl font-bold">
              {error ? '여기서 멈췄어요' : message}
            </p>
            <span className="text-[15px] font-medium text-accent">{percent}%</span>
          </div>
          <div
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={percent}
            className="h-3 overflow-hidden rounded-full bg-track"
          >
            <div
              className="h-full rounded-full bg-accent transition-[width] duration-500"
              style={{ width: `${percent}%` }}
            />
          </div>
          <span className="text-right text-[13px] text-muted">
            경과 {formatElapsed(now - (startedAt ?? now))}
          </span>
        </div>
        <p className="flex items-center gap-2 rounded-full bg-accent-soft px-4 py-2 text-[15px] text-accent">
          <span aria-hidden="true">⚠</span>
          너무 복잡한 사진은 결과물이 잘 나오지 않을 수 있어요!
        </p>
      </section>
    </main>
  )
}
