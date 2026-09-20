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

export function isGraphFile(data: unknown): data is GraphFile {
  return (
    isRecord(data) &&
    typeof data.imageId === 'string' &&
    Array.isArray(data.edges) &&
    data.edges.every(
      (e: unknown) =>
        isRecord(e) &&
        typeof e.from === 'number' &&
        typeof e.to === 'number' &&
        typeof e.confidence === 'number',
    )
  )
}

export function isAssignFile(data: unknown): data is AssignFile {
  return isRecord(data) && typeof data.imageId === 'string' && isRecord(data.regionToSheet)
}

export function isPlaceFile(data: unknown): data is PlaceFile {
  return isRecord(data) && typeof data.imageId === 'string' && isRecord(data.sheetZ)
}
