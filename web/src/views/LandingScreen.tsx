import { useJobStore } from '../store/useJobStore'
import { Logo } from './Logo'
import { UploadButton } from './UploadButton'

// 종이 겹겹 무대. 언덕 셋과 나무 — Figma '1 · 시작' 의 배경과 같다.
function Stage() {
  const tree = (x: number, y: number, s: number) => (
    <g transform={`translate(${x} ${y}) scale(${s})`} className="fill-sheet-3">
      <rect x="17" y="68" width="6" height="22" />
      <polygon points="20,0 32,34 8,34" />
      <polygon points="20,18 36,52 4,52" />
      <polygon points="20,38 40,72 0,72" />
    </g>
  )
  return (
    <svg
      viewBox="0 0 1440 1024"
      preserveAspectRatio="xMidYMax slice"
      className="pointer-events-none absolute inset-0 h-full w-full"
      aria-hidden="true"
    >
      <defs>
        <filter id="paper-shadow" x="-10%" y="-20%" width="120%" height="140%">
          <feDropShadow dx="0" dy="-6" stdDeviation="9" floodColor="#2a211b" floodOpacity="0.14" />
        </filter>
      </defs>
      <circle cx="1250" cy="160" r="90" className="fill-accent-soft" />
      <circle cx="1250" cy="160" r="55" className="fill-accent" />
      <ellipse
        cx="720"
        cy="1070"
        rx="950"
        ry="280"
        className="fill-sheet-0"
        filter="url(#paper-shadow)"
      />
      <ellipse
        cx="920"
        cy="1110"
        rx="800"
        ry="260"
        className="fill-sheet-1"
        filter="url(#paper-shadow)"
      />
      <ellipse
        cx="590"
        cy="1145"
        rx="750"
        ry="240"
        className="fill-sheet-2"
        filter="url(#paper-shadow)"
      />
      {tree(150, 800, 1.4)}
      {tree(235, 840, 1)}
      {tree(1180, 820, 1.3)}
      {tree(1270, 865, 0.9)}
      {tree(1340, 835, 1.1)}
    </svg>
  )
}

export function LandingScreen() {
  const showSample = useJobStore((s) => s.showSample)
  return (
    <main className="relative flex min-h-screen flex-col overflow-hidden">
      <Stage />
      <header className="relative z-10 px-16 pt-10">
        <Logo />
      </header>
      <section className="relative z-10 flex flex-1 flex-col items-center justify-center gap-5 px-6 pb-48 text-center">
        <h1 className="text-[clamp(56px,9vw,128px)] leading-[1.1] font-bold tracking-[-0.02em]">
          Paper-<span className="text-accent">Theater</span>
        </h1>
        <p className="text-[clamp(18px,2vw,28px)] text-muted">당신의 기억을 출력해보세요.</p>
        <div className="mt-5">
          <UploadButton label="사진 업로드" size="large" />
        </div>
        <p className="text-[13px] text-muted">jpg · png · 최대 30 MB</p>
        <button
          type="button"
          onClick={showSample}
          className="cursor-pointer text-[13px] text-muted underline underline-offset-4 hover:text-ink"
        >
          샘플 결과 먼저 보기
        </button>
      </section>
    </main>
  )
}
