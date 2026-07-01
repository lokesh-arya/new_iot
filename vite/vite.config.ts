import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      // This tells Vite: "Send any requests starting with /api to port 8000"
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      }
    }
  }
})