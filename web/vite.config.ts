import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // 사진 업로드 · 진행 상태 · 결과 파일은 scripts/serve.py (기본 8000) 가 받는다
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
