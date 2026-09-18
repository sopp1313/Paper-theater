export async function loadJson<T>(
  url: string,
  isValid: (data: unknown) => data is T,
): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) {
    throw new Error(`Failed to load JSON at ${url}: ${res.status} ${res.statusText}`)
  }

  const contentType = res.headers.get('content-type') ?? ''
  if (!contentType.includes('application/json')) {
    throw new Error(`Expected JSON at ${url} but got content-type "${contentType}"`)
  }

  const data: unknown = await res.json()
  if (!isValid(data)) {
    throw new Error(`JSON at ${url} does not match the expected schema`)
  }
  return data
}
