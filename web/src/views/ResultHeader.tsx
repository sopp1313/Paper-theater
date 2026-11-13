import { useAppStore, type ViewMode } from '../store/useAppStore'
import { Logo } from './Logo'
import { UploadButton } from './UploadButton'

const VIEW_TABS: { mode: ViewMode; label: string }[] = [
  { mode: 'graph', label: '그래프' },
  { mode: 'scene', label: '3D 씬' },
  { mode: 'plan', label: '도면' },
]

// 결과 화면 상단 — 로고 · 뷰 전환 · 새 사진 올리기
export function ResultHeader() {
  const viewMode = useAppStore((s) => s.viewMode)
  const setViewMode = useAppStore((s) => s.setViewMode)
  return (
    <header className="grid grid-cols-[1fr_auto_1fr] items-center px-8 pt-6">
      <Logo />
      <div role="tablist" aria-label="뷰 모드" className="flex gap-1 rounded-full bg-track p-1">
        {VIEW_TABS.map(({ mode, label }) => {
          const on = viewMode === mode
          return (
            <button
              key={mode}
              type="button"
              role="tab"
              aria-selected={on}
              onClick={() => setViewMode(mode)}
              className={[
                'cursor-pointer rounded-full px-[18px] py-2 text-[15px] transition',
                on
                  ? 'bg-surface font-medium shadow-[0_2px_6px_rgb(42_33_27/0.12)]'
                  : 'text-muted hover:text-ink',
              ].join(' ')}
            >
              {label}
            </button>
          )
        })}
      </div>
      <div className="justify-self-end">
        <UploadButton label="새 사진 올리기" variant="secondary" />
      </div>
    </header>
  )
}
