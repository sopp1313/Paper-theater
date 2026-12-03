import { useEffect, useMemo, useState } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { DoubleSide, SRGBColorSpace, TextureLoader, type Texture } from 'three'
import { loadDrawingFromUrl, type DrawingSet } from '../lib/drawing'
import { jobFilesUrl } from '../lib/jobs'
import { partColor } from '../lib/drawingLayout'
import { cameraDistance, orbitLimits, placeSheets, type SheetPlacement } from '../lib/sceneLayout'
import { selectGapScale, useAppStore } from '../store/useAppStore'

// J6-6 3D 뷰 최소 기능. 시트를 z 에 띄우고, 인쇄 그림 (print_NN.png) 을 입히고, 관람 각도를 θ 로 제한한다.
// 시트 표시 여부는 도면 뷰와 같은 스토어 layerVisibility (키 'sheet-N') 를 쓴다.

const SAMPLE_URL = '/dummy/drawing'
const WIDTH = 720
const HEIGHT = 540
const FOV_DEG = 35

function useTexture(url: string | null): Texture | null {
  const [loaded, setLoaded] = useState<{ url: string; tex: Texture } | null>(null)
  useEffect(() => {
    if (!url) return
    let cancelled = false
    new TextureLoader().load(
      url,
      (tex) => {
        tex.colorSpace = SRGBColorSpace
        if (!cancelled) setLoaded({ url, tex })
      },
      undefined,
      () => {}, // 그림이 없으면 단색 판으로 둔다
    )
    return () => {
      cancelled = true
    }
  }, [url])
  return loaded && loaded.url === url ? loaded.tex : null
}

function Sheet({ placed }: { placed: SheetPlacement }) {
  const { part, center } = placed
  const visible = useAppStore((s) => s.layerVisibility[part.id] !== false)
  const tex = useTexture(part.printUrl)
  if (!visible) return null

  // 인쇄 그림은 사진 영역만이고 원점 = 사진 왼쪽 위 = SVG 좌표 (0, 0) 이다. 탭은 그 밖 (위 · 아래 · 좌우) 으로
  // 나오므로 viewBox 원점만큼 비켜서 붙인다. 좌우 탭은 대칭이라 사진 폭 = SVG 폭 + 2 × 원점 x
  const img = tex?.image as { width: number; height: number } | undefined
  const photoW = part.widthMm + 2 * part.originXMm
  const texH = img ? (photoW * img.height) / img.width : part.heightMm
  const photoTop = center[1] + part.heightMm / 2 + part.originYMm
  return (
    <mesh position={tex ? [center[0], photoTop - texH / 2, center[2]] : center}>
      <planeGeometry args={[tex ? photoW : part.widthMm, tex ? texH : part.heightMm]} />
      {/* key: 그림이 도착하면 머티리얼을 새로 만든다. map 만 바꾸면 셰이더가 다시 컴파일되지 않아 안 보인다 */}
      {tex ? (
        // 알파 0 인 곳은 종이가 없는 곳이다
        <meshBasicMaterial key="print" map={tex} transparent alphaTest={0.01} side={DoubleSide} />
      ) : (
        <meshBasicMaterial
          key="plain"
          color={partColor(part)}
          transparent
          opacity={0.45}
          side={DoubleSide}
          depthWrite={false}
        />
      )}
    </mesh>
  )
}

function Scene({ drawing }: { drawing: DrawingSet }) {
  const thetaDeg = useAppStore((s) => s.thetaDeg)
  const gapScale = useAppStore(selectGapScale)
  const placed = useMemo(() => placeSheets(drawing.parts, gapScale), [drawing, gapScale])
  const limits = orbitLimits(thetaDeg)

  const zs = placed.map((p) => p.z)
  const midZ = zs.length ? (Math.min(...zs) + Math.max(...zs)) / 2 : 0
  const h = Math.max(0, ...placed.map((p) => p.part.heightMm))
  const dist = cameraDistance(placed, FOV_DEG, WIDTH / HEIGHT)
  const target: [number, number, number] = [0, h / 2, midZ]

  return (
    <>
      {placed.map((p) => (
        <Sheet key={p.part.id} placed={p} />
      ))}
      <OrbitControls
        // key 로 θ · 장면이 바뀔 때 카메라를 정면으로 되돌려 제한 밖에 남지 않게 한다
        key={`${drawing.imageId}-${thetaDeg}`}
        makeDefault
        target={target}
        enablePan={false}
        minAzimuthAngle={limits.minAzimuth}
        maxAzimuthAngle={limits.maxAzimuth}
        minPolarAngle={limits.minPolar}
        maxPolarAngle={limits.maxPolar}
        minDistance={dist * 0.4}
        maxDistance={dist * 1.6}
      />
      <PlaceCamera position={[0, h / 2, midZ + dist]} />
    </>
  )
}

function PlaceCamera({ position }: { position: [number, number, number] }) {
  const camera = useThree((s) => s.camera)
  const [x, y, z] = position
  useEffect(() => {
    camera.position.set(x, y, z)
    camera.lookAt(x, y, z - 1)
  }, [camera, x, y, z])
  return null
}

export function SceneView() {
  const [drawing, setDrawing] = useState<DrawingSet | null>(null)
  const [error, setError] = useState<string | null>(null)
  const thetaDeg = useAppStore((s) => s.thetaDeg)

  const jobId = useAppStore((s) => s.jobId)

  useEffect(() => {
    loadDrawingFromUrl(jobId ? jobFilesUrl(jobId) : SAMPLE_URL)
      .then((next) => {
        setDrawing(next)
        setError(null)
      })
      .catch((e: unknown) => setError(String(e)))
  }, [jobId])

  return (
    <figure className="flex flex-col gap-2">
      <div style={{ width: WIDTH, height: HEIGHT }} className="bg-neutral-900">
        {drawing && (
          <Canvas camera={{ fov: FOV_DEG, near: 1, far: 5000, position: [0, 0, 300] }}>
            <Scene drawing={drawing} />
          </Canvas>
        )}
      </div>
      <figcaption className="text-sm">
        {error ?? `정면 기준 좌우 · 상하 ±${thetaDeg}° 까지만 돌릴 수 있다 (θ 슬라이더)`}
      </figcaption>
    </figure>
  )
}
