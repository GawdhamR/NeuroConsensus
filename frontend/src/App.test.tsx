import { describe, expect, it, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import { App } from './App'

vi.mock('./api/client', () => ({
  backendMode: async () => ({mode:'Backend unavailable', detail:'Backend could not be reached.'}),
  api: async () => ({items:[]}),
  apiDownload: async () => new Blob(),
  uploadFile: async () => ({sha256:'test'}),
}))

describe('App', () => {
  it('shows the clinical-use boundary and backend state', async () => {
    render(<App />)
    expect(screen.getByText(/Retrospective research only/i)).toBeInTheDocument()
    expect(await within(screen.getByRole('banner')).findByText(/Backend unavailable/i)).toBeInTheDocument()
  })
})
