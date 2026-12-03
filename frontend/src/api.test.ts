import { describe, expect, it } from 'vitest'
import { errorDetail, json } from './api'
import { highlightParts } from './playground'

describe('search presentation', () => {
  it('highlights a complete identifier without highlighting a different code', () => {
    const parts = highlightParts('Try AX-417 or AX-471.', ['ax-417'])
    expect(parts.filter(part => part.match).map(part => part.value)).toEqual(['AX-417'])
  })

  it('preserves document text as plain strings', () => {
    const source = '<script>text</script>'
    expect(highlightParts(source, ['text']).map(part => part.value).join('')).toBe(source)
  })

  it('renders API validation errors and encodes request bodies', () => {
    expect(errorDetail([{ msg: 'Invalid Top-K' }], 'Request failed')).toBe('Invalid Top-K')
    expect(json('POST', { top_k: 5 }).body).toBe('{"top_k":5}')
  })
})
