import { useAppStore, type LambdaWeights, type ViewMode } from '../store/useAppStore'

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
    <label style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      <span>
        {label}: {display}
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  )
}

const LAMBDA_KEYS: (keyof LambdaWeights)[] = ['d', 's', 'c', 'w']
const VIEW_MODES: ViewMode[] = ['graph', 'scene', 'plan']

export function ControlPanel() {
  const thetaDeg = useAppStore((s) => s.thetaDeg)
  const k = useAppStore((s) => s.k)
  const maxK = useAppStore((s) => s.maxK)
  const lambda = useAppStore((s) => s.lambda)
  const viewMode = useAppStore((s) => s.viewMode)
  const setThetaDeg = useAppStore((s) => s.setThetaDeg)
  const setK = useAppStore((s) => s.setK)
  const setLambda = useAppStore((s) => s.setLambda)
  const setViewMode = useAppStore((s) => s.setViewMode)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12, padding: 16 }}>
      <Slider
        label="θ (관람 반각, deg)"
        value={thetaDeg}
        min={0}
        max={90}
        step={1}
        onChange={setThetaDeg}
        format={(v) => v.toFixed(0)}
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
      <div style={{ display: 'flex', gap: 8 }}>
        {VIEW_MODES.map((mode) => (
          <button
            key={mode}
            type="button"
            onClick={() => setViewMode(mode)}
            disabled={viewMode === mode}
          >
            {mode}
          </button>
        ))}
      </div>
    </div>
  )
}
