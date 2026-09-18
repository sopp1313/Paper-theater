import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'

// J1-3 확인용: three + @react-three/fiber + @react-three/drei가 실제로 함께 뜨는지 검증
export function SceneView() {
  return (
    <div style={{ width: 320, height: 240, background: '#000' }}>
      <Canvas camera={{ position: [2, 2, 2] }}>
        <ambientLight intensity={0.6} />
        <directionalLight position={[3, 3, 3]} />
        <mesh>
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial color="orange" />
        </mesh>
        <OrbitControls />
      </Canvas>
    </div>
  )
}
