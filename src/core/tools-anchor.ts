/**
 * Deterministic mechanical tool anchors: signature extraction, ordered [ops]
 * lines with explicit tail flush, latest-outcome merge, read manifest dedupe
 * and supersede detection. No model calls and no hardcoded project paths.
 */

export type ToolOutcome = 'pending' | 'ok' | 'fail'

export interface ToolCallObservation {
  readonly seq: number
  readonly callId?: string
  readonly name: string
  readonly arguments: string
  /** Explicit tool metadata wins over the universal read-only verb inference. */
  readonly readOnly?: boolean
}

export interface ToolResultObservation {
  readonly seq: number
  readonly callId?: string
  readonly isError: boolean
}

export interface ToolAnchorFinish {
  readonly lines: string[]
  readonly rawReads: number
  readonly retainedReads: number
}

const MAX_OPS_LINE_CHARS = 240

/** Tools whose prompts are represented as first-class To-* transcript entries. */
export const MESSAGE_TOOLS: ReadonlySet<string> = new Set(['subagent', 'subagent_fork', 'send_message', 'schedule_create'])

/** Universal top-level intent field names, matched case-insensitively. */
export const INTENT_FIELD_NAMES = [
  'description', 'desc', 'purpose', 'intent', 'summary', 'reason', 'title', 'label',
] as const

/** Universal top-level target field names, matched case-insensitively. */
export const TARGET_FIELD_NAMES = [
  'path', 'file_path', 'filePath', 'file', 'target', 'url', 'query', 'pattern', 'command', 'cmd',
] as const

/** Generic read-only verbs; tools are not classified by a hardcoded allowlist. */
export const READ_ONLY_VERB_PREFIXES = ['read', 'get', 'list', 'search', 'find', 'grep', 'glob'] as const

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function nonEmptyString(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim().length > 0 ? value : undefined
}

function shorten(text: string, maxChars: number): string {
  const oneLine = text.replace(/\s+/g, ' ').trim()
  if (maxChars <= 0) return ''
  if (oneLine.length <= maxChars) return oneLine
  if (maxChars === 1) return '…'
  return oneLine.slice(0, maxChars - 1) + '…'
}

function basenameOf(path: string): string {
  const norm = normalizeResourcePath(path)
  const index = norm.lastIndexOf('/')
  return index >= 0 ? norm.slice(index + 1) || norm : norm
}

export function normalizeResourcePath(raw: string): string {
  let path = raw.trim().replace(/\\/g, '/').replace(/\/+/g, '/')
  while (path.startsWith('./')) path = path.slice(2)
  if (path.length > 1 && path.endsWith('/')) path = path.slice(0, -1)
  return path
}

export function parseToolArgs(raw: unknown): Record<string, unknown> {
  if (isRecord(raw)) return raw
  if (typeof raw !== 'string') return {}
  try {
    const parsed: unknown = JSON.parse(raw)
    return isRecord(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

const PATH_FIELD_NAMES = ['file_path', 'filePath', 'target_file', 'path', 'file'] as const

interface FoundArg {
  readonly key: string
  readonly lower: string
  readonly value: string
}

function findArg(args: Record<string, unknown>, names: readonly string[]): FoundArg | undefined {
  const byLower = new Map<string, string>()
  for (const key of Object.keys(args)) {
    const lower = key.toLowerCase()
    if (!byLower.has(lower)) byLower.set(lower, key)
  }
  for (const name of names) {
    const key = byLower.get(name.toLowerCase())
    if (key === undefined) continue
    const value = nonEmptyString(args[key])
    if (value !== undefined) return { key, lower: name.toLowerCase(), value }
  }
  return undefined
}

/** Universal read-only classifier: explicit metadata first, then generic verb prefix. */
export function isReadOnlyToolName(name: string): boolean {
  const normalized = name
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/[^A-Za-z0-9]+/g, ' ')
    .trim()
    .toLowerCase()
  const head = normalized.split(' ')[0] ?? ''
  return (READ_ONLY_VERB_PREFIXES as readonly string[]).includes(head)
}

function firstCommandToken(command: string): string | undefined {
  const tokens = command.trim().split(/\s+/)
  for (const token of tokens) {
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(token)) continue
    if (token === '&' || token === 'env') continue
    const clean = token.replace(/^['"]|['"]$/g, '')
    if (clean.length > 0) return shorten(clean, 32)
  }
  return undefined
}

/** Last-resort shell heredoc lead line; excludes obvious JS comment lines. */
function heredocLead(command: string): string | undefined {
  const match = /<<-?\s*['"]?([A-Za-z_][A-Za-z0-9_-]*)['"]?[^\n]*\r?\n([\s\S]*?)\r?\n\1(?:\r?\n|$)/.exec(command)
  if (match === null) return undefined
  const body = match[2] ?? ''
  for (const rawLine of body.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (line.length === 0) continue
    if (line.startsWith('//') || line.startsWith('*') || line.startsWith('/*') || line.startsWith('<!--')) continue
    return shorten(line, 80)
  }
  return undefined
}

function targetHint(args: Record<string, unknown>): string | undefined {
  const target = findArg(args, TARGET_FIELD_NAMES)
  if (target === undefined) return undefined
  if (target.lower === 'command' || target.lower === 'cmd') {
    return heredocLead(target.value) ?? firstCommandToken(target.value) ?? shorten(target.value, 48)
  }
  if ((PATH_FIELD_NAMES as readonly string[]).map(value => value.toLowerCase()).includes(target.lower)) {
    return shorten(basenameOf(target.value), 48)
  }
  return shorten(target.value, 48)
}

function targetDisplay(target: FoundArg): string {
  if (target.lower === 'command' || target.lower === 'cmd') {
    return heredocLead(target.value) ?? firstCommandToken(target.value) ?? shorten(target.value, 140)
  }
  return shorten(target.value, 140)
}

/**
 * signatureOf NEVER returns undefined. Priority:
 * 1) description/purpose/intent/summary (+ short target/command first word);
 * 2) toolName + first path/core string parameter;
 * 3) bounded shell heredoc lead (JS comment lines filtered), then safe fallback.
 */
export function signatureOf(name: string, rawArgs: unknown): string {
  const tool = (nonEmptyString(name) ?? 'tool').trim()
  const args = parseToolArgs(rawArgs)
  const intent = findArg(args, INTENT_FIELD_NAMES)
  if (intent !== undefined) {
    const hint = targetHint(args)
    return shorten(tool + ': ' + shorten(intent.value, 100) + (hint === undefined ? '' : ' [' + hint + ']'), 140)
  }

  const target = findArg(args, TARGET_FIELD_NAMES)
  if (target !== undefined) return shorten(tool + ': ' + targetDisplay(target), 140)

  for (const value of Object.values(args)) {
    const text = nonEmptyString(value)
    if (text !== undefined) return shorten(tool + ': ' + shorten(text, 100), 140)
  }

  const keys = Object.keys(args)
  if (keys.length > 0) return shorten(tool + ': ' + keys.slice(0, 3).join(','), 140)
  const primitive = Object.values(args).find(value => typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean')
  if (primitive !== undefined) return shorten(tool + ': ' + String(primitive), 140)
  const raw = typeof rawArgs === 'string' ? rawArgs.trim() : ''
  if (raw.length > 0) return shorten(tool + ': ' + raw, 140)
  return tool
}

function pathOfArgs(args: Record<string, unknown>): string | undefined {
  const found = findArg(args, PATH_FIELD_NAMES)
  return found === undefined ? undefined : normalizeResourcePath(found.value)
}

function patchPathsOfArgs(args: Record<string, unknown>): string[] {
  const paths: string[] = []
  const regex = /^\*\*\* (?:Update|Add|Delete|Move to) File: (.+)$/gm
  for (const value of Object.values(args)) {
    const patch = nonEmptyString(value)
    if (patch === undefined) continue
    regex.lastIndex = 0
    let match: RegExpExecArray | null
    while ((match = regex.exec(patch)) !== null) {
      if (match[1] !== undefined) paths.push(normalizeResourcePath(match[1]))
    }
  }
  return paths
}

function writePathsOf(args: Record<string, unknown>): string[] {
  const direct = pathOfArgs(args)
  const paths = direct === undefined ? [] : [direct]
  paths.push(...patchPathsOfArgs(args))
  return [...new Set(paths.filter(path => path.length > 0))]
}

function readRecordOf(name: string, args: Record<string, unknown>): { key: string; filePath?: string; display: string } {
  const path = pathOfArgs(args)
  const detail = findArg(args, ['pattern', 'query', 'glob'])?.value ?? ''
  if (path !== undefined) {
    const label = detail.length > 0 ? name + ' ' + shorten(detail, 60) + ' in ' + path : name + ' ' + path
    return { key: 'file:' + path, filePath: path, display: shorten(label, 140) }
  }
  if (detail.length > 0) return { key: name + ':' + detail, display: shorten(name + ' ' + detail, 140) }
  return { key: name, display: name }
}

interface PendingOp {
  readonly seq: number
  readonly callId?: string
  readonly tool: string
  readonly signature: string
  readonly mergeKey?: string
  readonly fileBase?: string
  outcome: ToolOutcome
}

interface GroupedOp {
  readonly tool: string
  readonly signature: string
  readonly mergeKey?: string
  readonly fileBase?: string
  readonly firstSeq: number
  lastSeq: number
  count: number
  outcome: ToolOutcome
}

function opGroupText(group: GroupedOp): string {
  const base = group.count > 1 && group.fileBase !== undefined ? group.fileBase : group.signature
  const count = group.count > 1 ? ' (×' + String(group.count) + ')' : ''
  const outcome = group.outcome === 'pending' ? ' (pending)' : group.outcome === 'fail' ? ' (fail)' : ' (ok)'
  return base + count + outcome
}

function makeOpsLines(groups: readonly GroupedOp[]): string[] {
  const lines: string[] = []
  let index = 0
  while (index < groups.length) {
    const firstSeq = groups[index]!.firstSeq
    let endIndex = index
    let parts = ''
    let lastLine = ''
    while (endIndex < groups.length) {
      const part = opGroupText(groups[endIndex]!)
      const candidateParts = parts.length > 0 ? parts + '; ' + part : part
      const candidate = '[ops seq=' + String(firstSeq) + '..' + String(groups[endIndex]!.lastSeq)
        + ': ' + candidateParts + ']'
      if (candidate.length > MAX_OPS_LINE_CHARS) break
      parts = candidateParts
      lastLine = candidate
      endIndex += 1
    }
    if (endIndex > index) {
      lines.push(lastLine)
      index = endIndex
      continue
    }

    // Even one grouped signature exceeds the line cap: truncate only that
    // signature, never the following operations (they move to following lines).
    const group = groups[index]!
    const prefix = '[ops seq=' + String(group.firstSeq) + '..' + String(group.lastSeq) + ': '
    const room = Math.max(1, MAX_OPS_LINE_CHARS - prefix.length - 1)
    let line = prefix + shorten(opGroupText(group), room) + ']'
    if (line.length > MAX_OPS_LINE_CHARS) line = line.slice(0, MAX_OPS_LINE_CHARS - 1) + ']'
    lines.push(line)
    index += 1
  }
  return lines
}

export class ToolAnchorBuilder {
  private pending: PendingOp[] = []
  private readonly pendingByCallId = new Map<string, PendingOp>()
  private readonly activeReads = new Map<string, { seq: number; filePath?: string; display: string }>()
  private rawReads = 0
  private finished = false

  observeCall(observation: ToolCallObservation): void {
    if (MESSAGE_TOOLS.has(observation.name) || observation.name === 'skill') return
    const args = parseToolArgs(observation.arguments)
    const readOnly = observation.readOnly ?? isReadOnlyToolName(observation.name)
    if (readOnly) {
      this.rawReads += 1
      const read = readRecordOf(observation.name, args)
      this.activeReads.set(read.key, { seq: observation.seq, ...(read.filePath === undefined ? {} : { filePath: read.filePath }), display: read.display })
      return
    }

    const writePaths = writePathsOf(args)
    if (writePaths.length > 0) {
      const written = new Set(writePaths)
      for (const [key, read] of this.activeReads) {
        if (read.filePath !== undefined && written.has(read.filePath)) this.activeReads.delete(key)
      }
    }

    const mergePath = writePaths.length === 1 ? writePaths[0] : undefined
    const mergeKey = mergePath === undefined ? undefined : observation.name + '\u0000' + mergePath
    const op: PendingOp = {
      seq: observation.seq,
      ...(observation.callId === undefined ? {} : { callId: observation.callId }),
      tool: observation.name,
      signature: signatureOf(observation.name, args),
      ...(mergeKey === undefined ? {} : { mergeKey }),
      ...(mergePath === undefined ? {} : { fileBase: observation.name + ' ' + basenameOf(mergePath) }),
      outcome: 'pending',
    }
    this.pending.push(op)
    if (observation.callId !== undefined) this.pendingByCallId.set(observation.callId, op)
  }

  observeResult(observation: ToolResultObservation): void {
    if (observation.callId === undefined) return
    const op = this.pendingByCallId.get(observation.callId)
    if (op !== undefined) op.outcome = observation.isError ? 'fail' : 'ok'
  }

  /** Flush all accumulated writes as [ops] lines, typically before assistant text. */
  flushOps(): string[] {
    if (this.pending.length === 0) return []
    const groups: GroupedOp[] = []
    for (const op of this.pending) {
      const last = groups[groups.length - 1]
      if (
        last !== undefined && op.mergeKey !== undefined && last.mergeKey === op.mergeKey
        && last.tool === op.tool && last.fileBase === op.fileBase
      ) {
        last.count += 1
        last.outcome = op.outcome
        last.lastSeq = op.seq
      } else {
        groups.push({
          tool: op.tool,
          signature: op.signature,
          ...(op.mergeKey === undefined ? {} : { mergeKey: op.mergeKey }),
          ...(op.fileBase === undefined ? {} : { fileBase: op.fileBase }),
          firstSeq: op.seq,
          lastSeq: op.seq,
          count: 1,
          outcome: op.outcome,
        })
      }
    }
    this.pending = []
    this.pendingByCallId.clear()
    return makeOpsLines(groups)
  }

  /** Force the final tail flush and append the deduped read manifest. */
  finish(): ToolAnchorFinish {
    if (this.finished) return { lines: [], rawReads: this.rawReads, retainedReads: this.activeReads.size }
    this.finished = true
    const lines = this.flushOps()
    const reads = [...this.activeReads.values()].sort((a, b) => a.seq - b.seq)
    if (this.rawReads > 0) {
      lines.push('<manifest reads="' + String(this.rawReads) + '->' + String(reads.length) + '">')
      for (const read of reads) {
        lines.push(read.display + ' [seq=' + String(read.seq) + ']')
      }
      lines.push('</manifest>')
    }
    return { lines, rawReads: this.rawReads, retainedReads: reads.length }
  }
}
