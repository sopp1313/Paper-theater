import { useEffect, useMemo, useRef, useState } from 'react'
import paper from 'paper'
import {
  loadDrawingFromFiles,
  loadDrawingFromUrl,
  type DrawingPart,
  type DrawingSet,
} from '../lib/drawing'
import {
  extentOf,
  layoutParts,
  partColor,
  type LayoutMode,
  type Placed,
} from '../lib/drawingLayout'
import { jobFilesUrl } from '../lib/jobs'
import { useAppStore } from '../store/useAppStore'

// J6-5 도면 뷰 초판. 파이프라인이 쓴 절단 SVG (mm 단위 viewBox) 를 Paper.js 로 보여준다.
// 시트는 0 번이 맨 앞. 시트 표시 여부는 스토어의 layerVisibility (키 'sheet-N' · 'base' · 'side') 를 쓴다.

// run_pipeline.py 의 p054 산출물 샘플. 실제 산출물은 data/out/pipeline/<id>/ 에서 파일 선택으로 연다
const SAMPLE_URL = '/dummy/drawing'
const WIDTH = 720
const HEIGHT = 540
const FIT_MARGIN = 0.92
const ZOOM_MIN = 0.5
const ZOOM_MAX = 80
const SCALE_BAR_MM = 10

function styleItem(item: paper.Item, color: string, translucent: boolean) {
  item.strokeColor = new paper.Color(color)
  item.strokeWidth = 1.2
  item.strokeScaling = false // 확대해도 선 굵기는 그대로 (화면 px)
  const fill = new paper.Color(color)
  fill.alpha = translucent ? 0.12 : 0
  item.fillColor = fill
  // 도면 안의 글자 (시트 번호 · 시트 표식) 는 선 없이 채운다
  for (const t of item.getItems({ class: paper.PointText })) {
    t.strokeColor = null
    t.fillColor = new paper.Color(color)
  }
}

function useDrawing() {
  const [set, setSet] = useState<DrawingSet | null>(null)
  const [source, setSource] = useState(SAMPLE_URL)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const jobId = useAppStore((s) => s.jobId)

  useEffect(() => {
    // 업로드한 작업이 있으면 그 결과 폴더, 없으면 더미 샘플
    loadDrawingFromUrl(jobId ? jobFilesUrl(jobId) : SAMPLE_URL)
      .then((next) => {
        setSet(next)
        setSource(jobId ? `업로드 ${jobId}` : SAMPLE_URL)
        setError(null)
      })
      .catch((e: unknown) => setError(String(e)))
  }, [jobId])

  async function loadFiles(files: File[]) {
    try {
      const { set: next, ignored } = await loadDrawingFromFiles(files)
      setSet(next)
      setSource(`${files.length} 개 파일`)
      setError(null)
      setNotice(ignored.length ? `무시한 파일: ${ignored.join(', ')}` : null)
    } catch (e) {
      setError(String(e))
    }
  }

  return { set, source, error, notice, loadFiles }
}

interface CanvasProps {
  placed: Placed[]
  visibility: Record<string, boolean>
  onZoom: (pxPerMm: number) => void
  onCursor: (mm: { x: number; y: number } | null) => void
  onWarn: (msg: string | null) => void
}

function DrawingCanvas({ placed, visibility, onZoom, onCursor, onWarn }: CanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const itemsRef = useRef(new Map<string, paper.Item>())
  const visRef = useRef(visibility)

  // 보이기 토글은 도면을 다시 만들지 않고 가시성만 바꾼다
  useEffect(() => {
    visRef.current = visibility
    for (const [id, item] of itemsRef.current) item.visible = visibility[id] !== false
  }, [visibility])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || placed.length === 0) return
    const scope = new paper.PaperScope()
    scope.setup(canvas)
    const items = itemsRef.current
    const translucent = placed.filter((p) => p.part.kind === 'sheet').length > 1
    const warnings: string[] = []

    for (const { part, x, y } of placed) {
      const item = scope.project.importSVG(part.svg, { expandShapes: false, insert: false })
      if (!item) continue
      // 읽은 크기가 viewBox (mm) 와 다르면 단위가 틀어진 것이다 (px · mm 혼동)
      const ratio = item.bounds.width / part.widthMm
      if (ratio < 0.9 || ratio > 1.01) {
        warnings.push(
          `${part.fileName}: Paper.js 가 읽은 폭 ${item.bounds.width.toFixed(1)} ≠ ${part.widthMm} mm`,
        )
      }
      // Paper.js 는 SVG 좌표를 그대로 쓴다. viewBox 왼쪽 위 (위 · 옆 탭이 있으면 음수) 를 (x, y) 에 맞춘다
      item.translate(new paper.Point(x - part.originXMm, y - part.originYMm))
      styleItem(item, partColor(part), translucent)
      item.visible = visRef.current[part.id] !== false
      scope.project.activeLayer.addChild(item)
      items.set(part.id, item)
    }
    const raf = requestAnimationFrame(() => onWarn(warnings.length ? warnings.join(' / ') : null))

    // 전체가 들어오게 맞춘다
    const ext = extentOf(placed)
    const view = scope.view
    const fit = Math.min(WIDTH / ext.w, HEIGHT / ext.h) * FIT_MARGIN
    view.zoom = fit
    view.center = new paper.Point(ext.w / 2, ext.h / 2)
    const rafZoom = requestAnimationFrame(() => onZoom(view.zoom))

    const point = (e: MouseEvent | WheelEvent) => {
      const r = canvas.getBoundingClientRect()
      return new paper.Point(e.clientX - r.left, e.clientY - r.top)
    }
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const viewPt = point(e)
      const before = view.viewToProject(viewPt)
      view.zoom = Math.min(
        Math.max(view.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15), fit * ZOOM_MIN),
        ZOOM_MAX,
      )
      // 커서 아래의 점이 그대로 있도록 중심을 옮긴다
      view.center = view.center.add(before.subtract(view.viewToProject(viewPt)))
      onZoom(view.zoom)
    }
    let drag: { x: number; y: number } | null = null
    const onDown = (e: PointerEvent) => {
      drag = { x: e.clientX, y: e.clientY }
      canvas.setPointerCapture(e.pointerId)
    }
    const onMove = (e: PointerEvent) => {
      const mm = view.viewToProject(point(e))
      onCursor({ x: mm.x, y: mm.y })
      if (!drag) return
      const d = new paper.Point(e.clientX - drag.x, e.clientY - drag.y)
      drag = { x: e.clientX, y: e.clientY }
      view.center = view.center.subtract(d.divide(view.zoom))
    }
    const onUp = (e: PointerEvent) => {
      drag = null
      canvas.releasePointerCapture(e.pointerId)
    }
    const onLeave = () => onCursor(null)
    canvas.addEventListener('wheel', onWheel, { passive: false })
    canvas.addEventListener('pointerdown', onDown)
    canvas.addEventListener('pointermove', onMove)
    canvas.addEventListener('pointerup', onUp)
    canvas.addEventListener('pointerleave', onLeave)

    return () => {
      cancelAnimationFrame(raf)
      cancelAnimationFrame(rafZoom)
      canvas.removeEventListener('wheel', onWheel)
      canvas.removeEventListener('pointerdown', onDown)
      canvas.removeEventListener('pointermove', onMove)
      canvas.removeEventListener('pointerup', onUp)
      canvas.removeEventListener('pointerleave', onLeave)
      items.clear()
      scope.project.remove()
      view.remove()
    }
  }, [placed, onZoom, onCursor, onWarn])

  return (
    <canvas
      ref={canvasRef}
      width={WIDTH}
      height={HEIGHT}
      style={{ width: WIDTH, height: HEIGHT }}
      className="cursor-grab touch-none border bg-white"
      aria-label="절단 도면"
    />
  )
}

function Row({ part }: { part: DrawingPart }) {
  const visible = useAppStore((s) => s.layerVisibility[part.id] !== false)
  const setVisible = useAppStore((s) => s.setLayerVisibility)
  const label =
    part.kind === 'sheet'
      ? `시트 ${part.sheet}${part.sheet === 0 ? ' (맨 앞)' : ''}`
      : part.kind === 'base'
        ? '바닥판'
        : part.kind === 'top'
          ? '위판'
          : '옆벽'
  return (
    <label className="flex items-center gap-2">
      <input type="checkbox" checked={visible} onChange={() => setVisible(part.id, !visible)} />
      <span
        aria-hidden
        className="inline-block h-3 w-3 rounded-sm"
        style={{ backgroundColor: partColor(part) }}
      />
      <span>
        {label}
        <span className="text-gray-500">
          {' '}
          · {part.widthMm.toFixed(1)}×{part.heightMm.toFixed(1)} mm
          {part.zMm !== null && ` · z ${part.zMm.toFixed(1)} mm`}
        </span>
      </span>
    </label>
  )
}

export function DrawingView() {
  const { set, source, error, notice, loadFiles } = useDrawing()
  const [mode, setMode] = useState<LayoutMode>('overlay')
  const [pxPerMm, setPxPerMm] = useState(0)
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null)
  const [warn, setWarn] = useState<string | null>(null)
  const visibility = useAppStore((s) => s.layerVisibility)

  const placed = useMemo(() => (set ? layoutParts(set.parts, mode) : []), [set, mode])

  return (
    <section className="flex gap-4">
      <figure className="relative">
        <DrawingCanvas
          placed={placed}
          visibility={visibility}
          onZoom={setPxPerMm}
          onCursor={setCursor}
          onWarn={setWarn}
        />
        {pxPerMm > 0 && (
          <div className="pointer-events-none absolute bottom-8 left-2 text-xs text-gray-700">
            <div
              className="h-1.5 border-x-2 border-b-2 border-gray-700"
              style={{ width: SCALE_BAR_MM * pxPerMm }}
            />
            {SCALE_BAR_MM} mm
          </div>
        )}
        <figcaption className="mt-1 text-xs text-gray-600">
          {cursor
            ? `x ${cursor.x.toFixed(1)} · y ${cursor.y.toFixed(1)} mm`
            : '휠: 확대 · 드래그: 이동'}
        </figcaption>
      </figure>
      <aside className="flex w-72 flex-col gap-3 text-sm">
        <label className="flex flex-col gap-1">
          <span>
            절단 SVG ({source}){set && ` · ${set.imageId}`}
          </span>
          <input
            type="file"
            accept=".svg,.json,image/svg+xml,application/json"
            multiple
            onChange={(e) => {
              const files = Array.from(e.target.files ?? [])
              if (files.length) void loadFiles(files)
            }}
          />
          <span className="text-xs text-gray-500">
            sheet_NN.svg · base.svg · top.svg · side_wall.svg (+ z.json 이면 z 표시).
            data/out/pipeline/&lt;id&gt;/
          </span>
        </label>
        {error && <p className="text-red-600">{error}</p>}
        {notice && <p className="text-amber-700">{notice}</p>}
        {warn && <p className="text-red-600">{warn}</p>}

        <fieldset className="flex gap-2">
          <legend>시트 배치</legend>
          {(['overlay', 'row'] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMode(m)}
              aria-pressed={mode === m}
              disabled={mode === m}
              className="rounded border px-2 py-1 disabled:opacity-50"
            >
              {m === 'overlay' ? '겹쳐 보기' : '나란히'}
            </button>
          ))}
        </fieldset>

        <fieldset className="flex flex-col gap-1">
          <legend>도면</legend>
          {set?.parts.map((p) => (
            <Row key={p.id} part={p} />
          ))}
          {set && set.parts.length === 0 && <p>도면 없음</p>}
        </fieldset>
      </aside>
    </section>
  )
}
