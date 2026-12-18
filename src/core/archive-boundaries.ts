/**
 * Quote lines in model/user prose that would otherwise look like a top-level
 * archive card or Markdown section boundary. The surrounding renderer owns the
 * real boundaries; prose is data and must never be able to close them early.
 */
export function escapeNestedArchiveBoundaries(body: string): string {
  return body.split('\n').map(line => {
    if (/^\s*>/.test(line)) return line
    if (/^\s*LOD\d+级(?:阶段)?归档，id：/.test(line)) return '> ' + line
    if (/^\s*---\s*$/.test(line)) return '> ' + line
    return line
  }).join('\n')
}
