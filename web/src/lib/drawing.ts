// J6-5 도면 뷰 입력. run_pipeline.py / run_assembly.py 가 쓴 절단 SVG (mm 단위 viewBox) 를 읽는다.
//   sheet_NN.svg   시트 절단 도면 (NN 이 0 이면 맨 앞)
//   base.svg       바닥판 (x-z 평면도)
//   top.svg        위판 (시트 위 탭을 끼운다. 바닥판과 같은 x-z 평면도)
//   side_wall.svg  옆벽 (측면 지지 탭을 달 때만)
//   z.json         { "0": 0.0, "1": 3.5, ... } 시트별 z [mm] (run_pipeline.py). 없어도 된다
//   assembly.json  run_assembly.py 의 z_mm 을 쓴다. 없어도 된다

export type DrawingKind = 'sheet' | 'base' | 'top' | 'side'

export interface DrawingPart {
  /** 스토어 layerVisibility 의 키. 'sheet-0' · 'base' · 'top' · 'side' */
  id: string
  kind: DrawingKind
  /** 시트 번호 (0 이 맨 앞). base · top · side 는 null */
  sheet: number | null
  fileName: string
  /** width · height 속성을 뗀 SVG 문자열 — 좌표는 viewBox 의 mm 그대로 */
  svg: string
  widthMm: number
  heightMm: number
  /** viewBox 왼쪽 위 [mm]. 시트는 사진 왼쪽 위가 0 이라 위 · 옆 탭이 있으면 음수다 */
  originXMm: number
  originYMm: number
  zMm: number | null
  /** 시트 인쇄 그림 (print_NN.png, RGBA). 3D 뷰가 시트 면에 입힌다. 없으면 null */
  printUrl: string | null
}

export interface DrawingSet {
  imageId: string
  parts: DrawingPart[]
}

interface IndexFile {
  imageId: string
  sheets: { sheet: number; file: string; zMm: number | null; print?: string | null }[]
  base: string | null
  top?: string | null
  sideWall: string | null
}

const SHEET_RE = /^sheet_(\d+)\.svg$/i

export function classifyName(name: string): { kind: DrawingKind; sheet: number | null } | null {
  const m = SHEET_RE.exec(name)
  if (m) return { kind: 'sheet', sheet: Number(m[1]) }
  if (/^base\.svg$/i.test(name)) return { kind: 'base', sheet: null }
  if (/^top\.svg$/i.test(name)) return { kind: 'top', sheet: null }
  if (/^side_wall\.svg$/i.test(name)) return { kind: 'side', sheet: null }
  return null
}

/** viewBox 의 원점 · 크기를 읽고, Paper.js 가 mm 단위 width/height 를 잘못 읽지 않게 두 속성을 뗀다. */
export function normalizeSvg(
  text: string,
  name: string,
): { svg: string; x: number; y: number; w: number; h: number } {
  const doc = new DOMParser().parseFromString(text, 'image/svg+xml')
  const root = doc.documentElement
  if (root.nodeName !== 'svg' || doc.querySelector('parsererror')) {
    throw new Error(`${name}: SVG 가 아니다`)
  }
  const vb = (root.getAttribute('viewBox') ?? '')
    .trim()
    .split(/[\s,]+/)
    .map(Number)
  if (vb.length !== 4 || vb.some((v) => !Number.isFinite(v)) || vb[2] <= 0 || vb[3] <= 0) {
    throw new Error(`${name}: viewBox 가 없거나 잘못됐다 (mm 단위 viewBox 가 필요하다)`)
  }
  root.removeAttribute('width')
  root.removeAttribute('height')
  const svg = new XMLSerializer().serializeToString(root)
  return { svg, x: vb[0], y: vb[1], w: vb[2], h: vb[3] }
}

function zFromJson(data: unknown): Map<number, number> {
  const out = new Map<number, number>()
  if (typeof data !== 'object' || data === null) return out
  const rec = data as Record<string, unknown>
  // assembly.json 은 z_mm 아래, z.json 은 최상위
  const z = typeof rec.z_mm === 'object' && rec.z_mm !== null ? rec.z_mm : rec
  for (const [k, v] of Object.entries(z as Record<string, unknown>)) {
    if (/^\d+$/.test(k) && typeof v === 'number' && Number.isFinite(v)) out.set(Number(k), v)
  }
  return out
}

function toPart(
  name: string,
  text: string,
  zs: Map<number, number>,
  printUrl: string | null = null,
): DrawingPart | null {
  const c = classifyName(name)
  if (!c) return null
  const { svg, x, y, w, h } = normalizeSvg(text, name)
  return {
    id: c.kind === 'sheet' ? `sheet-${c.sheet}` : c.kind,
    kind: c.kind,
    sheet: c.sheet,
    fileName: name,
    svg,
    widthMm: w,
    heightMm: h,
    originXMm: x,
    originYMm: y,
    zMm: c.sheet === null ? null : (zs.get(c.sheet) ?? null),
    printUrl: c.sheet === null ? null : printUrl,
  }
}

function sortParts(parts: DrawingPart[]): DrawingPart[] {
  const rank = { sheet: 0, base: 1, top: 2, side: 3 } as const
  return [...parts].sort((a, b) => rank[a.kind] - rank[b.kind] || (a.sheet ?? 0) - (b.sheet ?? 0))
}

async function fetchText(url: string): Promise<string> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${url}: ${res.status} ${res.statusText}`)
  return res.text()
}

/** index.json 이 있는 폴더 (public/dummy/drawing) 를 읽는다. */
export async function loadDrawingFromUrl(baseUrl: string): Promise<DrawingSet> {
  const index = JSON.parse(await fetchText(`${baseUrl}/index.json`)) as IndexFile
  const zs = new Map(index.sheets.flatMap((s) => (s.zMm === null ? [] : [[s.sheet, s.zMm]])))
  const names = [
    ...index.sheets.map((s) => s.file),
    ...(index.base ? [index.base] : []),
    ...(index.top ? [index.top] : []),
    ...(index.sideWall ? [index.sideWall] : []),
  ]
  const printOf = new Map(
    index.sheets.map((s) => [s.file, s.print ? `${baseUrl}/${s.print}` : null]),
  )
  const parts = await Promise.all(
    names.map(async (n) =>
      toPart(n, await fetchText(`${baseUrl}/${n}`), zs, printOf.get(n) ?? null),
    ),
  )
  return { imageId: index.imageId, parts: sortParts(parts.filter((p) => p !== null)) }
}

/** 파일 선택으로 고른 SVG (+ z.json · assembly.json) 를 읽는다. 이름이 맞지 않는 파일은 무시하고 알린다. */
export async function loadDrawingFromFiles(
  files: File[],
): Promise<{ set: DrawingSet; ignored: string[] }> {
  let zs = new Map<number, number>()
  for (const f of files) {
    if (/^(z|assembly)\.json$/i.test(f.name)) {
      zs = zFromJson(JSON.parse(await f.text()))
    }
  }
  const parts: DrawingPart[] = []
  const ignored: string[] = []
  for (const f of files) {
    if (/\.json$/i.test(f.name)) continue
    const p = toPart(f.name, await f.text(), zs)
    if (p) parts.push(p)
    else ignored.push(f.name)
  }
  if (parts.length === 0) {
    throw new Error('sheet_NN.svg · base.svg · top.svg · side_wall.svg 중 읽을 수 있는 파일이 없다')
  }
  return { set: { imageId: '(선택한 파일)', parts: sortParts(parts) }, ignored }
}
