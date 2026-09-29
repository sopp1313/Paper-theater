import type { GraphEdge, GraphFile } from '../types/schema'

// 순환 성분을 뷰에서 따로 계산해 JSON 의 scc_id_* 와 대조한다 (J2-4).
// 정의는 예은 graph/cycles.py 의 cyclic_components 와 같게 맞춘다.
//   - 크기 2 이상 SCC 만 순환 성분 (스키마가 self-loop 를 금지)
//   - 성분 안은 region_id 오름차순, 성분끼리는 최솟값 오름차순 → 이 순서가 번호
//   - deleted 간선은 제외 (인계 문서 안 A)

export type EdgeScope = 'adj' | 'all'

export function inScope(e: GraphEdge, scope: EdgeScope): boolean {
  return !e.deleted && (scope === 'all' || e.type === 'adj')
}

/** Tarjan. 재귀 없이 돌려 큰 그래프에서도 스택이 넘치지 않게 한다. */
function tarjan(ids: number[], adj: Map<number, number[]>): number[][] {
  const index = new Map<number, number>()
  const low = new Map<number, number>()
  const onStack = new Set<number>()
  const stack: number[] = []
  const out: number[][] = []
  let counter = 0

  for (const root of ids) {
    if (index.has(root)) continue
    const work: [number, number][] = [[root, 0]]
    index.set(root, counter)
    low.set(root, counter++)
    stack.push(root)
    onStack.add(root)

    while (work.length > 0) {
      const top = work[work.length - 1]
      const [node, i] = top
      const next = adj.get(node) ?? []
      if (i < next.length) {
        top[1] = i + 1
        const w = next[i]
        if (!index.has(w)) {
          index.set(w, counter)
          low.set(w, counter++)
          stack.push(w)
          onStack.add(w)
          work.push([w, 0])
        } else if (onStack.has(w)) {
          low.set(node, Math.min(low.get(node)!, index.get(w)!))
        }
        continue
      }
      work.pop()
      if (work.length > 0) {
        const parent = work[work.length - 1][0]
        low.set(parent, Math.min(low.get(parent)!, low.get(node)!))
      }
      if (low.get(node) === index.get(node)) {
        const comp: number[] = []
        let w: number
        do {
          w = stack.pop()!
          onStack.delete(w)
          comp.push(w)
        } while (w !== node)
        out.push(comp)
      }
    }
  }
  return out
}

export interface CycleInfo {
  /** 순환 성분 목록. 번호 = 배열 인덱스 */
  components: number[][]
  /** region_id → 성분 번호 (순환 성분에 속하지 않으면 없음) */
  sccId: Map<number, number>
  /** 범위 안 간선 수 (deleted 제외) */
  nEdges: number
}

export function cyclicComponents(g: GraphFile, scope: EdgeScope): CycleInfo {
  const ids = g.vertices.map((v) => v.region_id).sort((a, b) => a - b)
  const adj = new Map<number, number[]>(ids.map((id) => [id, []]))
  let nEdges = 0
  for (const e of g.edges) {
    if (!inScope(e, scope)) continue
    adj.get(e.u)!.push(e.v)
    nEdges++
  }
  const components = tarjan(ids, adj)
    .filter((c) => c.length > 1)
    .map((c) => c.sort((a, b) => a - b))
    .sort((a, b) => a[0] - b[0])
  const sccId = new Map<number, number>()
  components.forEach((c, i) => c.forEach((rid) => sccId.set(rid, i)))
  return { components, sccId, nEdges }
}

export function edgeInCycle(e: GraphEdge, scope: EdgeScope, info: CycleInfo): boolean {
  if (!inScope(e, scope)) return false
  const a = info.sccId.get(e.u)
  return a !== undefined && a === info.sccId.get(e.v)
}

/** CSV cycle_stats 의 scc_members 열과 같은 표기: 성분은 |, 영역은 , */
export function formatMembers(components: number[][]): string {
  return components.map((c) => c.join(',')).join('|')
}

export interface Mismatch {
  what: string
  json: string
  view: string
}

/**
 * JSON 에 적힌 scc_id_* / in_cycle_* 를 뷰 계산과 비교한다.
 * 정점·간선 필드가 둘 다 없으면(1.0) null. 한쪽만 있으면 있는 쪽만 대조한다.
 */
export function crossCheck(g: GraphFile, scope: EdgeScope, info: CycleInfo): Mismatch[] | null {
  const vKey = scope === 'adj' ? 'scc_id_adj' : 'scc_id_all'
  const eKey = scope === 'adj' ? 'in_cycle_adj' : 'in_cycle_all'
  const hasVertexIds = g.vertices.some((v) => v[vKey] !== undefined)
  const hasEdgeFlags = g.edges.some((e) => e[eKey] !== undefined)
  if (!hasVertexIds && !hasEdgeFlags) return null

  const out: Mismatch[] = []
  for (const v of hasVertexIds ? g.vertices : []) {
    const json = v[vKey] ?? null
    const view = info.sccId.get(v.region_id) ?? null
    if (json !== view) {
      out.push({ what: `정점 ${v.region_id} ${vKey}`, json: String(json), view: String(view) })
    }
  }
  for (const e of g.edges) {
    const json = e[eKey]
    if (json === undefined) continue
    const view = edgeInCycle(e, scope, info)
    if (json !== view) {
      out.push({ what: `간선 ${e.u}→${e.v} ${eKey}`, json: String(json), view: String(view) })
    }
  }
  return out
}
