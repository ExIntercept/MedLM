import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // Keep the API on the page's origin in development so the SameSite=Strict
  // session cookie is sent (localhost:5173 -> 127.0.0.1:8600 would be cross-site).
  server: {
    proxy: {
      '/api': { target: 'http://127.0.0.1:8600', changeOrigin: true },
    },
  },
  test: {
    environment: 'jsdom',
    include: ['src/**/*.test.{js,jsx}'],
  },
})
