import { ControlPanel } from './views/ControlPanel'
import { SceneView } from './views/SceneView'
import { useAppStore } from './store/useAppStore'
import './App.css'

function App() {
  const viewMode = useAppStore((s) => s.viewMode)

  return (
    <section id="center" style={{ display: 'flex', gap: 24, padding: 24 }}>
      <ControlPanel />
      {viewMode === 'scene' && <SceneView />}
    </section>
  )
}

export default App
