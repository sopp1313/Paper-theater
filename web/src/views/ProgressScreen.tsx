import { useEffect, useState } from 'react'
import { STAGE_DESCRIPTIONS, STAGE_LABELS, type StageInfo } from '../lib/jobs'
import { useJobStore } from '../store/useJobStore'
import { Logo } from './Logo'

type Row = {
  name: string
  status: 'done' | 'active' | 'failed' | 'pending'
  seconds: number | null
}

function rowsOf(stages: Record<string, StageInfo> | undefined): Row[] {
  const entries: [string, StageInfo][] = stages
    ? Object.entries(stages).filter(([, r]) => r.status !== 'off') // 끈 단계 (--no-print) 는 숨긴다
    : Object.keys(STAGE_LABELS).map((k) => [k, { status: 'skipped', seconds: null }])
  return entries.map(([name, r]) => ({
    name,
    seconds: r.seconds,
    status:
      r.status === 'ok'
        ? 'done'
        : r.status === 'running'
          ? 'active'
          : r.status === 'failed'
            ? 'failed'
            : 'pending',
  }))
}

function formatElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
  return s >= 60 ? `${Math.floor(s / 60)}분 ${s % 60}초` : `${s}초`
}

function StatusIcon({ status }: { status: Row['status'] }) {
  if (status === 'done')
    return (
      <span className="grid size-6 shrink-0 place-items-center rounded-full bg-done">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">
          <path
            d="M2.5 7.5l3 3 6-6.5"
            stroke="#fffdf8"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </span>
    )
  if (status === 'active')
    return (
      <span className="relative grid size-6 shrink-0 place-items-center rounded-full border-[2.5px] border-accent">
        <span className="absolute inset-0 animate-ping rounded-full border-2 border-accent opacity-40" />
        <span className="size-2.5 rounded-full bg-accent" />
      </span>
    )
  if (status === 'failed')
    return (
      <span className="grid size-6 shrink-0 place-items-center rounded-full bg-accent text-sm font-bold text-surface">
        !
      </span>
    )
  return <span className="size-6 shrink-0 rounded-full border-2 border-line" />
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

// 진행 화면 — 지금 도는 단계를 왼쪽 큰 카드와 오른쪽 목록에서 함께 강조한다.
export function ProgressScreen() {
  const { job, fileName, error, startedAt, reset } = useJobStore()
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (error) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [error])

  const rows = rowsOf(job?.stages)
  const doneCount = rows.filter((r) => r.status === 'done').length
  const total = rows.length
  const currentIdx = rows.findIndex((r) => r.status === 'active' || r.status === 'failed')
  const current = currentIdx >= 0 ? rows[currentIdx] : null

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

      <div className="grid flex-1 gap-10 lg:grid-cols-[600px_1fr]">
        <section className="flex flex-col justify-between gap-8 rounded-[28px] border border-line bg-surface p-10 shadow-card">
          <div className="flex flex-col gap-5">
            <span className="inline-flex w-fit items-center gap-2 rounded-full bg-accent-soft px-3.5 py-1.5 text-[15px] font-medium text-accent">
              <span className="size-2 rounded-full bg-accent" />
              {current
                ? `${error ? '멈춘 단계' : '지금 실행 중'} · ${currentIdx + 1} / ${total} 단계`
                : '서버에서 차례를 기다리는 중'}
            </span>
            <h2 className="text-[72px] leading-[88px] font-bold tracking-[-0.02em]">
              {current ? (STAGE_LABELS[current.name] ?? current.name) : '대기 중'}
            </h2>
            <p className="text-lg text-muted">
              {current ? (STAGE_DESCRIPTIONS[current.name] ?? '') : '곧 시작합니다'}
            </p>
          </div>
          <SheetStack />
          <div className="flex flex-col gap-2.5">
            <div className="flex justify-between text-[15px]">
              <span className="font-medium">{doneCount}단계 완료</span>
              <span className="text-[13px] text-muted">
                경과 {formatElapsed(now - (startedAt ?? now))}
              </span>
            </div>
            <div className="h-3 overflow-hidden rounded-full bg-track">
              <div
                className="h-full rounded-full bg-accent transition-[width] duration-500"
                style={{ width: `${total ? (doneCount / total) * 100 : 0}%` }}
              />
            </div>
          </div>
        </section>

        <section className="rounded-[28px] border border-line bg-surface p-7 shadow-card">
          <h2 className="mb-2 text-2xl font-bold">파이프라인</h2>
          <ol className="flex flex-col gap-1">
            {rows.map((r) => (
              <li
                key={r.name}
                aria-current={r.status === 'active' ? 'step' : undefined}
                className={[
                  'flex h-12 items-center gap-3.5 rounded-xl px-4',
                  r.status === 'active' || r.status === 'failed'
                    ? 'border-[1.5px] border-accent bg-accent-soft'
                    : 'border-[1.5px] border-transparent',
                ].join(' ')}
              >
                <StatusIcon status={r.status} />
                <span
                  className={[
                    'flex-1 text-[15px]',
                    r.status === 'active' || r.status === 'failed' ? 'font-bold' : '',
                    r.status === 'pending' ? 'text-muted' : '',
                  ].join(' ')}
                >
                  {STAGE_LABELS[r.name] ?? r.name}
                </span>
                <span
                  className={[
                    'text-[13px]',
                    r.status === 'active' || r.status === 'failed'
                      ? 'font-medium text-accent'
                      : 'text-muted',
                  ].join(' ')}
                >
                  {r.status === 'done'
                    ? r.seconds != null
                      ? `${r.seconds}s`
                      : ''
                    : r.status === 'active'
                      ? '진행 중…'
                      : r.status === 'failed'
                        ? '실패'
                        : '대기'}
                </span>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </main>
  )
}
