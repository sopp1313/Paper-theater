import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'

// J1-3 확인용: three + @react-three/fiber + @react-three/drei가 실제로 함께 뜨는지 검증
export function SceneView() {
  return (
    <figure className="h-60 w-80 bg-black">
      <Canvas camera={{ position: [2, 2, 2] }}>
        <ambientLight intensity={0.6} />
        <directionalLight position={[3, 3, 3]} />
        <mesh>
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial color="orange" />
        </mesh>
        <OrbitControls />
      </Canvas>
      <figcaption className="sr-only">3D 미리보기</figcaption>
    </figure>
  )
}
