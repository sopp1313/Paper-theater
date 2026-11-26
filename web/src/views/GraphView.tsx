import { useEffect, useMemo, useRef, useState } from 'react'
import * as d3 from 'd3'
import type { GraphEdge, GraphFile, GraphVertex } from '../types/schema'
import { jobFilesUrl } from '../lib/jobs'
import { loadJson } from '../lib/loadJson'
import { useAppStore } from '../store/useAppStore'
import { isGraphFile } from '../lib/schemaGuards'
import {
  crossCheck,
  cyclicComponents,
  edgeInCycle,
  formatMembers,
  inScope,
  type CycleInfo,
  type EdgeScope,
} from '../lib/scc'

// J2-1 D3 force 그래프 뷰, J2-2 SCC·순환 간선 색 구분,
// J2-3 삭제 간선·분할 정점 표시 자리, J2-4 JSON 순환 표시와 뷰 계산 대조.

// 예은 Y2-0 이 dummy/graph.json 을 1.1 로 교체하면 그 경로로 되돌리고 샘플 파일은 지운다
const DUMMY_URL = '/dummy/graph_v11_sample.json'
const WIDTH = 720
const HEIGHT = 540
const R_MIN = 6
const R_MAX = 24
const NEUTRAL = '#9ca3af'
const CYCLE_EDGE = '#dc2626'
const MUTED_OPACITY = 0.15

interface SimNode extends d3.SimulationNodeDatum {
  id: number
  vertex: GraphVertex
}

/** 업로드한 사진과 영역 중심. 정점을 사진 속 그 영역 자리에 놓는다 (run_pipeline 의 export 단계가 쓴다) */
interface PhotoLayout {
  url: string
  width: number
  height: number
  /** region_id → [x, y] (사진 px, 작업 해상도) */
  centroids: Map<number, [number, number]>
}

async function loadLayout(jobId: string): Promise<PhotoLayout | null> {
  const base = jobFilesUrl(jobId)
  const res = await fetch(`${base}/centroids.json`)
  if (!res.ok) return null // 내보내기 전 결과 (사진 · 중심이 없다) 는 자유 배치로 그린다
  const doc = (await res.json()) as {
    width?: number
    height?: number
    centroids?: Record<string, [number, number]>
  }
  if (!doc.width || !doc.height || !doc.centroids) return null
  return {
    url: `${base}/photo.jpg`,
    width: doc.width,
    height: doc.height,
    centroids: new Map(Object.entries(doc.centroids).map(([k, v]) => [Number(k), v])),
  }
}

interface SimLink extends d3.SimulationLinkDatum<SimNode> {
  edge: GraphEdge
}

function useGraph() {
  const [graph, setGraph] = useState<GraphFile | null>(null)
  const [source, setSource] = useState(DUMMY_URL)
  const [error, setError] = useState<string | null>(null)
  const [loaded, setLoaded] = useState<{ jobId: string; layout: PhotoLayout | null } | null>(null)

  const jobId = useAppStore((s) => s.jobId)

  useEffect(() => {
    let stale = false
    if (jobId) {
      loadLayout(jobId)
        .then((layout) => {
          if (!stale) setLoaded({ jobId, layout })
        })
        .catch(() => undefined)
    }
    return () => {
      stale = true
    }
  }, [jobId])

  useEffect(() => {
    // 업로드한 작업이 있으면 파이프라인이 내보낸 graph.json, 없으면 더미 샘플
    const url = jobId ? `${jobFilesUrl(jobId)}/graph.json` : DUMMY_URL
    loadJson(url, isGraphFile)
      .then((next) => {
        setGraph(next)
        setSource(jobId ? `업로드 ${jobId}` : DUMMY_URL)
        setError(null)
      })
      .catch((e: unknown) => setError(String(e)))
  }, [jobId])

  async function loadFile(file: File) {
    try {
      const data: unknown = JSON.parse(await file.text())
      if (!isGraphFile(data)) throw new Error(`${file.name}: 그래프 스키마(1.0/1.1)와 맞지 않음`)
      setGraph(data)
      setSource(file.name)
      setError(null)
    } catch (e) {
      setError(String(e))
    }
  }

  // 다른 작업의 사진이 남아 보이지 않게, 지금 jobId 와 같을 때만 쓴다
  const layout = jobId && loaded?.jobId === jobId ? loaded.layout : null
  return { graph, source, error, layout, loadFile }
}

export function GraphView() {
  const { graph, source, error, layout, loadFile } = useGraph()
  const [onPhoto, setOnPhoto] = useState(true)
  const [scope, setScope] = useState<EdgeScope>('adj')
  const [showDeleted, setShowDeleted] = useState(true)
  const [depthLayout, setDepthLayout] = useState(false)

  const info = useMemo(() => (graph ? cyclicComponents(graph, scope) : null), [graph, scope])
  const mismatches = useMemo(
    () => (graph && info ? crossCheck(graph, scope, info) : null),
    [graph, scope, info],
  )

  return (
    <section className="flex gap-4">
      <GraphCanvas
        graph={graph}
        info={info}
        scope={scope}
        showDeleted={showDeleted}
        depthLayout={depthLayout}
        layout={onPhoto ? layout : null}
      />
      <aside className="flex w-72 flex-col gap-3 text-sm">
        <label className="flex flex-col gap-1">
          <span>그래프 JSON ({source})</span>
          <input
            type="file"
            accept="application/json,.json"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void loadFile(f)
            }}
          />
        </label>
        {error && <p className="text-red-600">{error}</p>}
        {graph?.vertices.length === 0 && <p>정점 없음 (그릴 것이 없다)</p>}

        <fieldset className="flex gap-2">
          <legend>순환 기준 간선</legend>
          {(['adj', 'all'] as const).map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setScope(s)}
              aria-pressed={scope === s}
              disabled={scope === s}
              className="rounded border px-2 py-1 disabled:opacity-50"
            >
              {s === 'adj' ? 'adj (G1 판정)' : 'all (참고)'}
            </button>
          ))}
        </fieldset>
        <label className="flex gap-2">
          <input
            type="checkbox"
            checked={showDeleted}
            onChange={(e) => setShowDeleted(e.target.checked)}
          />
          삭제된 간선 보이기
        </label>
        {layout && (
          <label className="flex gap-2">
            <input
              type="checkbox"
              checked={onPhoto}
              onChange={(e) => setOnPhoto(e.target.checked)}
            />
            사진 위에 놓기 (정점 = 그 영역의 위치)
          </label>
        )}
        <label className="flex gap-2">
          <input
            type="checkbox"
            checked={depthLayout}
            disabled={layout !== null && onPhoto}
            onChange={(e) => setDepthLayout(e.target.checked)}
          />
          깊이 순으로 가로 정렬 (왼쪽이 앞)
        </label>

        {graph && info && <CycleSummary graph={graph} info={info} mismatches={mismatches} />}
        <Legend />
      </aside>
    </section>
  )
}

function CycleSummary({
  graph,
  info,
  mismatches,
}: {
  graph: GraphFile
  info: CycleInfo
  mismatches: ReturnType<typeof crossCheck>
}) {
  const sizes = info.components.map((c) => c.length)
  return (
    <div className="flex flex-col gap-1">
      <h3 className="font-semibold">순환 통계 (뷰 계산, cycle_stats.csv 와 같은 열)</h3>
      <dl className="grid grid-cols-2 gap-x-2">
        <dt>n_vertices</dt>
        <dd>{graph.vertices.length}</dd>
        <dt>n_edges</dt>
        <dd>{info.nEdges}</dd>
        <dt>n_scc_ge2</dt>
        <dd>{sizes.length}</dd>
        <dt>n_scc_ge3</dt>
        <dd>{sizes.filter((s) => s >= 3).length}</dd>
        <dt>max_scc_size</dt>
        <dd>{sizes.length ? Math.max(...sizes) : 0}</dd>
        <dt>scc_sizes</dt>
        <dd>{sizes.join(';') || '-'}</dd>
        <dt>has_scc_ge3</dt>
        <dd>{sizes.some((s) => s >= 3) ? 1 : 0}</dd>
      </dl>
      <p className="break-all">scc_members: {formatMembers(info.components) || '-'}</p>

      <h3 className="mt-2 font-semibold">JSON 대조</h3>
      {mismatches === null && <p>JSON 에 scc_id 가 없음 (1.0). 뷰 계산만 표시</p>}
      {mismatches?.length === 0 && <p className="text-green-700">JSON 의 순환 표시와 일치</p>}
      {mismatches && mismatches.length > 0 && (
        <ul className="text-red-600">
          {mismatches.map((m) => (
            <li key={m.what}>
              {m.what}: JSON {m.json} / 뷰 {m.view}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function Legend() {
  return (
    <div className="flex flex-col gap-1">
      <h3 className="font-semibold">범례</h3>
      <svg width={260} height={118} className="text-xs">
        <line x1={4} x2={44} y1={10} y2={10} stroke={NEUTRAL} strokeWidth={2} />
        <text x={52} y={14}>
          adj 간선 (굵기 ∝ √w, 최대 w 기준)
        </text>
        <line
          x1={4}
          x2={44}
          y1={28}
          y2={28}
          stroke={NEUTRAL}
          strokeWidth={2}
          strokeDasharray="6 4"
        />
        <text x={52} y={32}>
          nonadj 간선
        </text>
        <line x1={4} x2={44} y1={46} y2={46} stroke={CYCLE_EDGE} strokeWidth={2} />
        <text x={52} y={50}>
          순환 성분 안 간선
        </text>
        <line
          x1={4}
          x2={44}
          y1={64}
          y2={64}
          stroke={NEUTRAL}
          strokeWidth={2}
          strokeDasharray="1 4"
          opacity={0.6}
        />
        <text x={52} y={68}>
          삭제된 간선 (deleted)
        </text>
        <circle
          cx={24}
          cy={86}
          r={7}
          fill={NEUTRAL}
          stroke="#111827"
          strokeWidth={1}
          strokeDasharray="3 2"
        />
        <text x={52} y={90}>
          분할로 생긴 정점 (split_from)
        </text>
        <circle cx={24} cy={106} r={7} fill={NEUTRAL} stroke="#111827" strokeWidth={3} />
        <text x={52} y={110}>
          프레임에 닿는 정점
        </text>
      </svg>
      <p>정점 색 = 순환 성분 번호, 회색 = 순환 없음. 크기 ∝ √면적</p>
    </div>
  )
}

interface CanvasProps {
  graph: GraphFile | null
  info: CycleInfo | null
  scope: EdgeScope
  showDeleted: boolean
  depthLayout: boolean
  /** 있으면 사진을 깔고 정점을 영역 중심에 고정한다 */
  layout: PhotoLayout | null
}

function GraphCanvas({ graph, info, scope, showDeleted, depthLayout, layout }: CanvasProps) {
  const svgRef = useRef<SVGSVGElement | null>(null)
  // 토글을 바꿔도 배치가 흩어지지 않게 마지막 위치를 기억한다
  const positions = useRef(new Map<number, { x: number; y: number }>())

  useEffect(() => {
    const svgEl = svgRef.current
    if (!svgEl || !graph || !info) return
    const svg = d3.select(svgEl)
    svg.selectAll('*').remove()
    // 정점이 없으면 d3.extent 가 undefined 라 스케일이 NaN 이 된다
    if (graph.vertices.length === 0) return

    const color = d3.scaleOrdinal<number, string>(d3.schemeTableau10)
    const areaExtent = d3.extent(graph.vertices, (v) => v.area) as [number, number]
    const radius = d3.scaleSqrt().domain(areaExtent).range([R_MIN, R_MAX])
    const depthX = d3
      .scaleLinear()
      .domain(d3.extent(graph.vertices, (v) => v.depth_repr) as [number, number])
      .range([R_MAX * 2, WIDTH - R_MAX * 2])
    const vertexColor = (v: GraphVertex) => {
      const id = info.sccId.get(v.region_id)
      return id === undefined ? NEUTRAL : color(id)
    }

    // 사진 배경 맞춤: 캔버스에 맞춰 줄이고 가운데에 둔다. 아래 정점 고정 좌표도 이 값을 쓰므로 먼저 구한다
    const fit = layout ? Math.min(WIDTH / layout.width, HEIGHT / layout.height) : 1
    const offX = layout ? (WIDTH - layout.width * fit) / 2 : 0
    const offY = layout ? (HEIGHT - layout.height * fit) / 2 : 0

    const nodes: SimNode[] = graph.vertices.map((v) => {
      const c = layout?.centroids.get(v.region_id)
      if (c) {
        // 사진 위: 영역 중심에 못 박는다 (힘 · 드래그로 움직이지 않는다)
        const x = offX + c[0] * fit
        const y = offY + c[1] * fit
        return { id: v.region_id, vertex: v, x, y, fx: x, fy: y }
      }
      return { id: v.region_id, vertex: v, ...(positions.current.get(v.region_id) ?? {}) }
    })
    const links: SimLink[] = graph.edges
      .filter((e) => showDeleted || !e.deleted)
      .map((e) => ({ source: e.u, target: e.v, edge: e }))

    const root = svg.append('g')
    // 사진 배경. 확대 · 이동은 사진과 함께 움직인다
    if (layout) {
      root
        .append('image')
        .attr('href', layout.url)
        .attr('x', offX)
        .attr('y', offY)
        .attr('width', layout.width * fit)
        .attr('height', layout.height * fit)
        .attr('opacity', 0.7)
        .attr('pointer-events', 'none')
    }
    svg.call(
      d3
        .zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.2, 5])
        .on('zoom', (ev) => root.attr('transform', ev.transform.toString())),
    )

    // 화살촉은 색별로 따로 둔다 (marker 는 선 색을 상속하지 않는다)
    const markerColors = [NEUTRAL, CYCLE_EDGE]
    svg
      .append('defs')
      .selectAll('marker')
      .data(markerColors)
      .join('marker')
      .attr('id', (_, i) => `arrow-${i}`)
      .attr('viewBox', '0 -5 10 10')
      .attr('refX', 10)
      .attr('markerWidth', 6)
      .attr('markerHeight', 6)
      .attr('orient', 'auto')
      .append('path')
      .attr('d', 'M0,-5L10,0L0,5')
      .attr('fill', (c) => c)

    // w 는 px 단위 기대 피해라 상한이 없다 (실제 그래프는 수백~천 단위). 최댓값으로 맞춰 1~4 px 로 그린다
    const maxW = d3.max(graph.edges, (e) => e.w) ?? 0
    const strokeOf = d3
      .scaleSqrt()
      .domain([0, maxW || 1])
      .range([1, 4])
      .clamp(true)

    const cyc = (e: GraphEdge) => edgeInCycle(e, scope, info)
    const link = root
      .append('g')
      .selectAll<SVGLineElement, SimLink>('line')
      .data(links)
      .join('line')
      .attr('stroke', (d) => (cyc(d.edge) ? CYCLE_EDGE : NEUTRAL))
      .attr('stroke-width', (d) => strokeOf(d.edge.w))
      .attr('stroke-dasharray', (d) =>
        d.edge.deleted ? '1 4' : d.edge.type === 'nonadj' ? '6 4' : null,
      )
      // 현재 기준 밖 간선(scope=adj 의 nonadj, 삭제 간선)은 흐리게
      .attr('opacity', (d) => (inScope(d.edge, scope) ? 0.9 : d.edge.deleted ? 0.6 : MUTED_OPACITY))
      .attr('marker-end', (d) => `url(#arrow-${cyc(d.edge) ? 1 : 0})`)
    link
      .append('title')
      .text(
        (d) =>
          `${d.edge.u} → ${d.edge.v} (${d.edge.type})\nw = ${d.edge.w}\n` +
          `boundary_len = ${d.edge.boundary_len ?? '-'}` +
          (d.edge.deleted ? '\n삭제됨' : ''),
      )

    const node = root
      .append('g')
      .selectAll<SVGGElement, SimNode>('g')
      .data(nodes)
      .join('g')
      .style('cursor', 'grab')
    node
      .append('circle')
      .attr('r', (d) => radius(d.vertex.area))
      .attr('fill', (d) => vertexColor(d.vertex))
      .attr('stroke', '#111827')
      .attr('stroke-width', (d) => (d.vertex.touches_frame ? 3 : 1))
      .attr('stroke-dasharray', (d) => (d.vertex.split_from != null ? '3 2' : null))
    node
      .append('text')
      .text((d) => d.id)
      .attr('text-anchor', 'middle')
      .attr('dy', '0.35em')
      .attr('font-size', 10)
      .attr('pointer-events', 'none')
      // 사진 위에서도 읽히게 흰 테두리를 두른다
      .attr('stroke', '#fff')
      .attr('stroke-width', 3)
      .attr('paint-order', 'stroke')
    node.append('title').text((d) => {
      const v = d.vertex
      const scc = info.sccId.get(v.region_id)
      return [
        `region ${v.region_id}`,
        `depth ${v.depth_repr.toFixed(3)} [${v.depth_min.toFixed(3)}, ${v.depth_max.toFixed(3)}]`,
        `area ${v.area} px`,
        `touches_frame ${v.touches_frame}`,
        `split_from ${v.split_from ?? '-'}`,
        `scc (${scope}) ${scc ?? '-'}`,
      ].join('\n')
    })

    const sim = d3
      .forceSimulation(nodes)
      .force(
        'link',
        d3
          .forceLink<SimNode, SimLink>(links)
          .id((d) => d.id)
          .distance(90),
      )
      .force('charge', d3.forceManyBody().strength(-250))
      .force(
        'collide',
        d3.forceCollide<SimNode>((d) => radius(d.vertex.area) + 4),
      )
      .force('y', d3.forceY(HEIGHT / 2).strength(0.05))
      .force(
        'x',
        depthLayout
          ? d3.forceX<SimNode>((d) => depthX(d.vertex.depth_repr)).strength(0.5)
          : d3.forceX(WIDTH / 2).strength(0.05),
      )

    // 선 끝을 원 테두리에서 멈춰 화살촉이 원에 가리지 않게 한다
    const trim = (d: SimLink) => {
      const s = d.source as SimNode
      const t = d.target as SimNode
      const dx = t.x! - s.x!
      const dy = t.y! - s.y!
      const len = Math.hypot(dx, dy) || 1
      const rs = radius(s.vertex.area)
      const rt = radius(t.vertex.area) + 2
      return {
        x1: s.x! + (dx * rs) / len,
        y1: s.y! + (dy * rs) / len,
        x2: t.x! - (dx * rt) / len,
        y2: t.y! - (dy * rt) / len,
      }
    }

    sim.on('tick', () => {
      link.each(function (d) {
        const p = trim(d)
        d3.select(this).attr('x1', p.x1).attr('y1', p.y1).attr('x2', p.x2).attr('y2', p.y2)
      })
      node.attr('transform', (d) => `translate(${d.x},${d.y})`)
      for (const n of nodes) positions.current.set(n.id, { x: n.x!, y: n.y! })
    })

    if (!layout) {
      node.call(
        d3
          .drag<SVGGElement, SimNode>()
          .on('start', (ev, d) => {
            if (!ev.active) sim.alphaTarget(0.3).restart()
            d.fx = d.x
            d.fy = d.y
          })
          .on('drag', (ev, d) => {
            d.fx = ev.x
            d.fy = ev.y
          })
          .on('end', (ev, d) => {
            if (!ev.active) sim.alphaTarget(0)
            d.fx = null
            d.fy = null
          }),
      )
    }

    return () => {
      sim.stop()
    }
  }, [graph, info, scope, showDeleted, depthLayout, layout])

  return (
    <figure className="border">
      <svg ref={svgRef} width={WIDTH} height={HEIGHT} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} />
      <figcaption className="sr-only">영역 가림 그래프</figcaption>
    </figure>
  )
}
