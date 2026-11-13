import { jobFilesUrl, jobZipUrl } from '../lib/jobs'
import { useAppStore, type LambdaWeights } from '../store/useAppStore'
import { useJobStore } from '../store/useJobStore'

interface SliderProps {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  format?: (value: number) => string
}

function Slider({ label, value, min, max, step, onChange, format }: SliderProps) {
  const display = format ? format(value) : value.toFixed(2)
  return (
    <label className="flex flex-col gap-2 text-[15px]">
      <span className="flex justify-between">
        <span>{label}</span>
        <span className="font-medium text-accent">{display}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-accent"
      />
    </label>
  )
}

const LAMBDA_KEYS: (keyof LambdaWeights)[] = ['d', 's', 'c', 'w']

const TAG = 'rounded-full border border-line px-2.5 py-0.5 text-[13px] hover:bg-track'

// 업로드 결과 — 전체 받기 (.zip) 와 시트별 SVG · PNG
function Downloads() {
  const jobId = useAppStore((s) => s.jobId)
  const index = useJobStore((s) => s.jobIndex)
  if (!jobId || !index) return null
  const base = jobFilesUrl(jobId)
  return (
    <section className="flex flex-col gap-3 border-b border-line pb-6">
      <h2 className="text-base font-bold">업로드 결과</h2>
      <span className="inline-flex w-fit items-center gap-2 rounded-full bg-track px-3 py-1.5 text-[15px] font-medium">
        <span className="size-2 rounded-full bg-done" />
        완료 · 시트 {index.sheets.length} 장
      </span>
      <a
        href={jobZipUrl(jobId)}
        download
        className="flex items-center gap-2 text-[15px] font-medium text-accent hover:underline"
      >
        <svg
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M12 4v12m0 0l-5-5m5 5l5-5M4 20h16" />
        </svg>
        전체 받기 (.zip)
      </a>
      <ul className="flex flex-col gap-2">
        {index.sheets.map((s) => (
          <li key={s.sheet} className="flex items-center gap-2 text-[15px]">
            <span className="flex-1">시트 {s.sheet}</span>
            <a className={TAG} href={`${base}/${s.file}`} download={s.file}>
              SVG
            </a>
            {s.print && (
              <a className={TAG} href={`${base}/${s.print}`} download={s.print}>
                PNG
              </a>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}

export function ControlPanel() {
  const thetaDeg = useAppStore((s) => s.thetaDeg)
  const k = useAppStore((s) => s.k)
  const maxK = useAppStore((s) => s.maxK)
  const lambda = useAppStore((s) => s.lambda)
  const setThetaDeg = useAppStore((s) => s.setThetaDeg)
  const setK = useAppStore((s) => s.setK)
  const setLambda = useAppStore((s) => s.setLambda)

  return (
    <aside className="flex w-[300px] shrink-0 flex-col gap-6 rounded-3xl border border-line bg-surface p-6 shadow-card">
      <Downloads />
      <fieldset className="flex flex-col gap-4">
        <legend className="mb-1 text-base font-bold">파라미터</legend>
        <Slider
          label="θ (관람 반각)"
          value={thetaDeg}
          min={0}
          max={90}
          step={1}
          onChange={setThetaDeg}
          format={(v) => `${v.toFixed(0)}°`}
        />
        <Slider
          label="K (시트 수)"
          value={k}
          min={1}
          max={maxK}
          step={1}
          onChange={setK}
          format={(v) => v.toFixed(0)}
        />
        {LAMBDA_KEYS.map((key) => (
          <Slider
            key={key}
            label={`λ_${key}`}
            value={lambda[key]}
            min={0}
            max={2}
            step={0.05}
            onChange={(value) => setLambda(key, value)}
          />
        ))}
      </fieldset>
    </aside>
  )
}
