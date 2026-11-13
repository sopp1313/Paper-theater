import { useRef } from 'react'
import { useJobStore } from '../store/useJobStore'

interface Props {
  label: string
  size?: 'large' | 'default'
  variant?: 'primary' | 'secondary'
}

const UPLOAD_ICON = 'M12 16V4m0 0L7 9m5-5l5 5M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2'

// 사진 한 장을 골라 파이프라인을 시작한다. 첫 화면과 결과 화면 상단이 함께 쓴다.
export function UploadButton({ label, size = 'default', variant = 'primary' }: Props) {
  const submitPhoto = useJobStore((s) => s.submitPhoto)
  const input = useRef<HTMLInputElement>(null)
  const large = size === 'large'
  const primary = variant === 'primary'
  return (
    <>
      <button
        type="button"
        onClick={() => input.current?.click()}
        className={[
          'inline-flex cursor-pointer items-center gap-2 rounded-full font-medium transition active:translate-y-px',
          large ? 'gap-3 px-10 py-5 text-[22px]' : 'px-5 py-2.5 text-[15px]',
          primary
            ? `bg-accent text-surface hover:brightness-105 ${large ? 'shadow-paper' : 'shadow-[0_3px_0_#8c2e1a]'}`
            : 'border border-line bg-surface text-ink hover:bg-track',
        ].join(' ')}
      >
        <svg
          width={large ? 28 : 20}
          height={large ? 28 : 20}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d={UPLOAD_ICON} />
        </svg>
        {label}
      </button>
      <input
        ref={input}
        type="file"
        accept="image/jpeg,image/png"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) void submitPhoto(f)
          e.target.value = ''
        }}
      />
    </>
  )
}
