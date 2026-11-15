// DRAFT — 임시 타입입니다.
// 0-8b 원칙에 따라 정식 스키마는 src/paper_theater/io/schema.py 에서 생성됩니다.
// [의존: 이예은 Y1-7] 완료 후 실제 필드로 교체 예정입니다.
//
// 그래프 타입(GraphFile)은 예은 인계 문서의 스키마 1.1 안을 그대로 옮겼다.
// scripts/gen_schema.py 가 생기면 그 출력으로 교체한다. 필드 이름을 여기서 바꾸지 않는다.
// Graph* 필드 집합은 tests/graph/test_schema_dts.py 가 Python GRAPH_SCHEMA 와 대조한다.

export interface AdjacencyPair {
  a: number // region_id
  b: number // region_id
  sharedBoundaryLength: number
}

export interface AdjacencyFile {
  imageId: string
  pairs: AdjacencyPair[]
}

export interface GraphImage {
  width: number
  height: number
}

export interface GraphVertex {
  region_id: number
  depth_repr: number
  area: number // px
  depth_min: number
  depth_max: number
  touches_frame: boolean
  // ---- 1.1 에서 추가. 1.0 파일에는 없다 ----
  split_from?: number | null // 분할로 생긴 정점이면 원본 region_id
  scc_id_adj?: number | null // adj 간선 기준 순환 성분 번호
  scc_id_all?: number | null // adj + nonadj 기준 순환 성분 번호
}

export type EdgeType = 'adj' | 'nonadj'

export interface GraphEdge {
  u: number // 가리는 쪽 (앞)
  v: number // 가려지는 쪽 (뒤)
  w: number // 순환 해소 비용 (px 단위 기대 피해, 상한 없음)
  type: EdgeType
  boundary_len: number | null // adj 는 px 정수, nonadj 는 null
  // ---- 1.1 에서 추가. 1.0 파일에는 없다 ----
  deleted?: boolean // 순환 해소 과정에서 삭제된 간선
  in_cycle_adj?: boolean
  in_cycle_all?: boolean
  confidence?: number | null // 관계 추출 원래 신뢰도 0..1, 측정 못 했으면 null
  distance_px?: number | null // #171: 비인접 간선의 영역 간 최단 거리 [px]. 인접 간선에는 없다
}

// 방향을 정하지 못한 쌍 (a < b). 순서 제약이 아니라서 edges 에 넣지 않는다. 1.1 에서 추가
export interface GraphUndecided {
  a: number // region_id
  b: number // region_id
  kind: EdgeType
  boundary_len: number | null // adj 는 px 정수, nonadj 는 null
  confidence: number | null
}

export interface GraphFile {
  schema_version: string
  image_id?: string // 1.1 에서 필수. 1.0 파일에는 없다
  image: GraphImage
  vertices: GraphVertex[]
  edges: GraphEdge[]
  undecided?: GraphUndecided[] // 1.1 에서 추가
}

export interface AssignFile {
  imageId: string
  regionToSheet: Record<number, number> // region_id -> sheet number
}

export interface PlaceFile {
  imageId: string
  sheetZ: Record<number, number> // sheet number -> z position [mm]
}
