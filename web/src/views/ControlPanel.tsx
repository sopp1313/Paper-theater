import { jobFilesUrl, jobZipUrl, type RunParams } from '../lib/jobs'
import { useAppStore, type LambdaWeights } from '../store/useAppStore'
import { useJobStore } from '../store/useJobStore'

interface SliderProps {
  label: string
  /** 라벨 아래 한 줄 설명. 기호 대신 사용자가 보는 변화로 쓴다 */
  hint: string
  /** 설명 아래 한 줄 더. 슬라이더를 쓸 때 알아 둘 점 */
  note?: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  format?: (value: number) => string
}

function Slider({ label, hint, note, value, min, max, step, onChange, format }: SliderProps) {
  const display = format ? format(value) : value.toFixed(2)
  return (
    <label className="flex flex-col gap-2 text-[15px]">
      <span className="flex justify-between">
        <span>{label}</span>
        <span className="font-medium text-accent">{display}</span>
      </span>
      <span className="-mt-1 text-[13px] text-muted">{hint}</span>
      {note && <span className="-mt-1.5 text-[13px] text-muted">{note}</span>}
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

// 비용 함수의 λ 가중치를 사용자 말로 옮긴 것. 값이 클수록 그 항을 더 중시한다 (docs/assign-cost.md)
const LAMBDA_SLIDERS: { key: keyof LambdaWeights; label: string; hint: string }[] = [
  { key: 'd', label: '깊이 살리기', hint: '높일수록 사진 속 원근을 그대로 따라요' },
  { key: 's', label: '물체 덜 쪼개기', hint: '높일수록 한 물체를 한 장에 담아요' },
  { key: 'c', label: '받침 줄이기', hint: '높일수록 세울 때 필요한 받침이 줄어요' },
  { key: 'w', label: '가는 부분 줄이기', hint: '높일수록 가위로 자르기 쉬워져요' },
]

const TAG = 'rounded-full border border-line px-2.5 py-0.5 text-[13px] hover:bg-track'

function DownloadIcon() {
  return (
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
  )
}

const BIG_LINK = 'flex items-center gap-2 text-[15px] font-medium text-accent hover:underline'

// 업로드 결과 — 전체 받기 (.zip) · 바로 인쇄할 PDF 와 시트별 SVG · PNG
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
      <a href={jobZipUrl(jobId)} download className={BIG_LINK}>
        <DownloadIcon />
        전체 받기 (.zip)
      </a>
      {index.printReady && (
        <a href={`${base}/${index.printReady}`} download={index.printReady} className={BIG_LINK}>
          <DownloadIcon />
          바로 인쇄 (.pdf, A4 실제 크기)
        </a>
      )}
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

// 슬라이더 값이 지금 결과를 만든 설정과 같은지. 같으면 다시 돌릴 이유가 없다.
// 간격은 미리보기 전용이라 (runParams 가 원래 값을 보낸다) 비교하지 않는다
function sameParams(a: RunParams, b: RunParams): boolean {
  return (
    a.thetaDeg === b.thetaDeg &&
    a.k === b.k &&
    LAMBDA_SLIDERS.every(({ key }) => a.lambda[key] === b.lambda[key])
  )
}

// 슬라이더 설정으로 같은 사진을 다시 돌린다. 범위는 scripts/serve.py 의 PARAM_RANGES 와 같다
function RerunButton() {
  const jobId = useAppStore((s) => s.jobId)
  const changed = useAppStore(
    (s) => s.baseline === null || !sameParams(s.runParams(), s.baseline.params),
  )
  const rerun = useJobStore((s) => s.rerun)
  const rerunError = useJobStore((s) => s.rerunError)
  const disabled = !jobId || !changed
  return (
    <div className="flex flex-col gap-2 pt-2">
      <button
        type="button"
        disabled={disabled}
        onClick={() => void rerun()}
        className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-full bg-accent px-5 py-2.5 text-[15px] font-medium text-surface shadow-[0_3px_0_#8c2e1a] transition hover:brightness-105 active:translate-y-px disabled:cursor-not-allowed disabled:opacity-50 disabled:shadow-none disabled:hover:brightness-100"
      >
        이 설정으로 다시 돌리기
      </button>
      {!jobId && (
        <span className="text-[13px] text-muted">사진을 올린 결과에서만 다시 돌릴 수 있어요</span>
      )}
      {rerunError && (
        <span role="alert" className="text-[13px] text-accent">
          {rerunError}
        </span>
      )}
    </div>
  )
}

export function ControlPanel() {
  const thetaDeg = useAppStore((s) => s.thetaDeg)
  const gapMm = useAppStore((s) => s.gapMm)
  const k = useAppStore((s) => s.k)
  const maxK = useAppStore((s) => s.maxK)
  const nSheets = useAppStore((s) => s.baseline?.nSheets ?? null)
  const lambda = useAppStore((s) => s.lambda)
  const setThetaDeg = useAppStore((s) => s.setThetaDeg)
  const setGapMm = useAppStore((s) => s.setGapMm)
  const setK = useAppStore((s) => s.setK)
  const setLambda = useAppStore((s) => s.setLambda)

  return (
    <aside className="flex w-[300px] shrink-0 flex-col gap-6 rounded-3xl border border-line bg-surface p-6 shadow-card">
      <Downloads />
      <fieldset className="flex flex-col gap-4">
        <legend className="mb-1 text-base font-bold">세부 조절</legend>
        <Slider
          label="보는 각도"
          hint="옆으로 이만큼 비켜서 봐도 자연스럽게 보여요"
          value={thetaDeg}
          min={5}
          max={45}
          step={1}
          onChange={setThetaDeg}
          format={(v) => `${v.toFixed(0)}°`}
        />
        <Slider
          label="앞뒤 시트 간격"
          hint="넓힐수록 입체감이 커지고 상자가 두꺼워져요"
          note="3D 화면에서만 보여 주고, 출력물엔 반영되지 않아요"
          value={gapMm}
          min={6}
          max={15}
          step={0.5}
          onChange={setGapMm}
          format={(v) => `${v.toFixed(1)} mm`}
        />
        <hr className="my-1 border-line/50" />
        <Slider
          label="최대 종이 장수"
          hint="이만큼까지 나눠요. 덜 써도 되면 더 적은 장수로 만들어요"
          note={nSheets === null ? undefined : `이번 결과는 ${nSheets}장이에요`}
          value={k}
          min={1}
          max={maxK}
          step={1}
          onChange={setK}
          format={(v) => `${v.toFixed(0)}장까지`}
        />
        {LAMBDA_SLIDERS.map(({ key, label, hint }) => (
          <Slider
            key={key}
            label={label}
            hint={hint}
            value={lambda[key]}
            min={0}
            max={2}
            step={0.05}
            onChange={(value) => setLambda(key, value)}
          />
        ))}
        <RerunButton />
      </fieldset>
    </aside>
  )
}
