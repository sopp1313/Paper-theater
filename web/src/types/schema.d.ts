// DRAFT — 임시 타입입니다.
// 0-8b 원칙에 따라 정식 스키마는 src/paper_theater/io/schema.py 에서 생성됩니다.
// [의존: 이예은 Y1-7] 완료 후 실제 필드로 교체 예정입니다.

export interface AdjacencyPair {
  a: number // region_id
  b: number // region_id
  sharedBoundaryLength: number
}

export interface AdjacencyFile {
  imageId: string
  pairs: AdjacencyPair[]
}

export interface GraphEdge {
  from: number // region_id (가리는 쪽)
  to: number // region_id (가려지는 쪽)
  confidence: number // 0..1
}

export interface GraphFile {
  imageId: string
  edges: GraphEdge[]
}

export interface AssignFile {
  imageId: string
  regionToSheet: Record<number, number> // region_id -> sheet number
}

export interface PlaceFile {
  imageId: string
  sheetZ: Record<number, number> // sheet number -> z position [mm]
}
