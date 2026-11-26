import { Component, type ErrorInfo, type ReactNode } from 'react'

// 한 뷰가 렌더 중에 터져도 앱 전체가 빈 화면이 되지 않게 그 뷰 자리만 안내로 바꾼다.
// App 에서 key 를 뷰 모드로 주므로 다른 탭으로 옮기면 새로 마운트되어 에러 상태가 풀린다.

interface Props {
  children: ReactNode
}

interface State {
  error: Error | null
}

export class ViewErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('뷰 렌더 실패', error, info.componentStack)
  }

  render() {
    const { error } = this.state
    if (!error) return this.props.children
    return (
      <div role="alert" className="flex flex-col items-start gap-3 py-10 text-[15px]">
        <p className="font-medium">이 화면을 그리다가 문제가 생겼어요.</p>
        <p className="text-[13px] text-muted">{error.message}</p>
        <button
          type="button"
          onClick={() => this.setState({ error: null })}
          className="cursor-pointer rounded-full border border-line px-4 py-1.5 hover:bg-track"
        >
          다시 그리기
        </button>
      </div>
    )
  }
}
