import { ControlPanel } from './views/ControlPanel'
import { GraphView } from './views/GraphView'
import { SceneView } from './views/SceneView'
import { useAppStore } from './store/useAppStore'

function App() {
  const viewMode = useAppStore((s) => s.viewMode)

  return (
    <main id="center" className="flex items-start gap-6 p-6">
      <ControlPanel />
      {viewMode === 'graph' && <GraphView />}
      {viewMode === 'scene' && <SceneView />}
    </main>
  )
}

export default App

