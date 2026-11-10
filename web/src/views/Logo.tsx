export function Logo() {
  return (
    <div className="flex items-center gap-3">
      <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
        <rect
          x="0"
          y="10"
          width="18"
          height="18"
          rx="4"
          className="fill-sheet-2 stroke-paper"
          strokeWidth="1.5"
        />
        <rect
          x="5"
          y="5"
          width="18"
          height="18"
          rx="4"
          className="fill-sheet-1 stroke-paper"
          strokeWidth="1.5"
        />
        <rect
          x="10"
          y="0"
          width="18"
          height="18"
          rx="4"
          className="fill-accent stroke-paper"
          strokeWidth="1.5"
        />
      </svg>
      <span className="text-base font-bold">Paper-Theater</span>
    </div>
  )
}
