import { ControlPanel } from './views/ControlPanel'
import { DrawingView } from './views/DrawingView'
import { GraphView } from './views/GraphView'
import { LandingScreen } from './views/LandingScreen'
import { ProgressScreen } from './views/ProgressScreen'
import { ResultHeader } from './views/ResultHeader'
import { SceneView } from './views/SceneView'
import { ViewErrorBoundary } from './views/ViewErrorBoundary'
import { useAppStore } from './store/useAppStore'
import { useJobStore } from './store/useJobStore'

// 사진 올리기 (landing) → 파이프라인 진행 (running) → 결과 세 뷰 (result)
function App() {
  const phase = useJobStore((s) => s.phase)
  const viewMode = useAppStore((s) => s.viewMode)

  if (phase === 'landing') return <LandingScreen />
  if (phase === 'running') return <ProgressScreen />

  return (
    <div className="flex min-h-screen flex-col gap-6">
      <ResultHeader />
      <main id="center" className="flex items-start gap-6 px-8 pb-8">
        <ControlPanel />
        <div className="min-w-0 flex-1 rounded-3xl border border-line bg-surface p-6 shadow-card">
          <ViewErrorBoundary key={viewMode}>
            {viewMode === 'graph' && <GraphView />}
            {viewMode === 'scene' && <SceneView />}
            {viewMode === 'plan' && <DrawingView />}
          </ViewErrorBoundary>
        </div>
      </main>
    </div>
  )
}

export default App
