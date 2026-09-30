import type { AdjacencyFile, AssignFile, GraphFile, PlaceFile } from '../types/schema'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

export function isAdjacencyFile(data: unknown): data is AdjacencyFile {
  return (
    isRecord(data) &&
    typeof data.imageId === 'string' &&
    Array.isArray(data.pairs) &&
    data.pairs.every(
      (p: unknown) =>
        isRecord(p) &&
        typeof p.a === 'number' &&
        typeof p.b === 'number' &&
        typeof p.sharedBoundaryLength === 'number',
    )
  )
}

const GRAPH_SCHEMA_VERSIONS = ['1.0', '1.1']

function isIntOrNull(value: unknown): boolean {
  return value === null || Number.isInteger(value)
}

function isOptional(value: unknown, check: (v: unknown) => boolean): boolean {
  return value === undefined || check(value)
}

function isGraphVertex(x: unknown): boolean {
  return (
    isRecord(x) &&
    Number.isInteger(x.region_id) &&
    typeof x.depth_repr === 'number' &&
    Number.isInteger(x.area) &&
    typeof x.depth_min === 'number' &&
    typeof x.depth_max === 'number' &&
    typeof x.touches_frame === 'boolean' &&
    isOptional(x.split_from, isIntOrNull) &&
    isOptional(x.scc_id_adj, isIntOrNull) &&
    isOptional(x.scc_id_all, isIntOrNull)
  )
}

function isGraphEdge(x: unknown): boolean {
  const isBool = (v: unknown) => typeof v === 'boolean'
  return (
    isRecord(x) &&
    Number.isInteger(x.u) &&
    Number.isInteger(x.v) &&
    typeof x.w === 'number' &&
    (x.type === 'adj' || x.type === 'nonadj') &&
    isIntOrNull(x.boundary_len) &&
    isOptional(x.deleted, isBool) &&
    isOptional(x.in_cycle_adj, isBool) &&
    isOptional(x.in_cycle_all, isBool)
  )
}

/**
 * 스키마 1.0 / 1.1 그래프. 간선 끝점이 정점 목록에 있는지도 본다 (d3 가 없는 노드에서 죽는다).
 * region_id 중복과 self-loop 는 Python 쪽 RegionGraph 와 같게 거부한다.
 */
export function isGraphFile(data: unknown): data is GraphFile {
  if (
    !isRecord(data) ||
    typeof data.schema_version !== 'string' ||
    !GRAPH_SCHEMA_VERSIONS.includes(data.schema_version) ||
    !isRecord(data.image) ||
    !Array.isArray(data.vertices) ||
    !Array.isArray(data.edges) ||
    !data.vertices.every(isGraphVertex) ||
    !data.edges.every(isGraphEdge)
  ) {
    return false
  }
  const ids = new Set((data.vertices as GraphFile['vertices']).map((v) => v.region_id))
  if (ids.size !== data.vertices.length) return false
  return (data.edges as GraphFile['edges']).every(
    (e) => e.u !== e.v && ids.has(e.u) && ids.has(e.v),
  )
}

export function isAssignFile(data: unknown): data is AssignFile {
  return isRecord(data) && typeof data.imageId === 'string' && isRecord(data.regionToSheet)
}

export function isPlaceFile(data: unknown): data is PlaceFile {
  return isRecord(data) && typeof data.imageId === 'string' && isRecord(data.sheetZ)
}
