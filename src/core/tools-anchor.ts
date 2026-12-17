/**
 * Deterministic mechanical tool anchors: signature extraction, ordered [ops]
 * lines with explicit tail flush, latest-outcome merge, read manifest dedupe
 * and supersede detection. No model calls and no hardcoded project paths.
 */

export type ToolOutcome = 'pending' | 'ok' | 'fail'

export interface ToolCallObservation {
  readonly seq: number
  readonly callId?: string
  /** Root enclosing call for a nested PTC dispatch (undefined for a root call). */
  readonly rootCallId?: string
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
/** Hard cap on distinct mechanical action bullets per turn; overflow is counted, never silently dropped. */
export const MAX_ACTION_LINES_PER_TURN = 20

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

/** Action-like fields whose list_/get_/read_ value marks a query as read-only. */
const READ_ONLY_ACTION_FIELDS = ['action', 'op', 'operation', 'method', 'verb'] as const
const READ_ONLY_ACTION_VALUE = /^(?:list|get|read)(?:$|[_-]|[A-Z])/
/** Explicitly known read-only domain tools whose names do not start with a generic read verb. */
const READ_ONLY_TOOL_NAMES: ReadonlySet<string> = new Set(['ctx_recall', 'ctx_exp_turn_summary'])
/** A generic executor description that promises only exploration, never a write. */
const READ_ONLY_EXPLORATION_DESCRIPTION = /^(?:list|inspect|check|scan|filter|find|read|view|search)(?:$|[\s:：\-—_(（])/i
const READ_ONLY_EXPLORATION_DESCRIPTION_ZH = /^(?:检查|查看|列出|扫描|统计)/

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
  if (READ_ONLY_TOOL_NAMES.has(name.trim().toLowerCase())) return true
  const head = normalized.split(' ')[0] ?? ''
  return (READ_ONLY_VERB_PREFIXES as readonly string[]).includes(head)
}

/** True when a generic executor's description explicitly promises read-only exploration. */
export function isReadOnlyExplorationDescription(description: string | undefined): boolean {
  if (description === undefined) return false
  const trimmed = description.trim()
  return READ_ONLY_EXPLORATION_DESCRIPTION.test(trimmed) || READ_ONLY_EXPLORATION_DESCRIPTION_ZH.test(trimmed)
}

/** True when explicit action-like arguments (action/op/method) name a list_/get_/read_ query. */
export function isReadOnlyActionArgs(args: Record<string, unknown>): boolean {
  for (const key of READ_ONLY_ACTION_FIELDS) {
    const value = args[key]
    if (typeof value === 'string' && READ_ONLY_ACTION_VALUE.test(value.trim())) return true
  }
  return false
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
  const detail = findArg(args, ['pattern', 'query', 'glob'])?.value
    ?? findArg(args, READ_ONLY_ACTION_FIELDS)?.value
    ?? ''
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
  readonly rootCallId?: string
  /** Present when this root call's description promises read-only exploration. */
  readonly exploration?: string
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
  failedCount: number
}

function opGroupText(group: GroupedOp): string {
  const outcome = group.outcome === 'pending' ? ' (pending)' : group.outcome === 'fail' ? ' (fail)' : ' (ok)'
  if (group.count <= 1) return group.signature + outcome
  const count = String(group.count)
  const mixedFailures = group.failedCount > 0 && group.failedCount < group.count
  const failed = mixedFailures ? '；失败 ' + String(group.failedCount) + ' 次' : ''
  if (group.fileBase !== undefined) return group.fileBase + ' (×' + count + failed + ')' + outcome
  if (mixedFailures && group.outcome === 'fail') {
    return group.signature + ' (共 ' + count + ' 次；失败 ' + String(group.failedCount) + ' 次；最终失败)'
  }
  const word = group.outcome === 'pending' ? 'pending' : group.outcome === 'fail' ? 'fail' : 'ok'
  return group.signature + ' (' + word + ' ×' + count + failed + ')'
}

function makeOpsLines(groups: readonly GroupedOp[]): string[] {
  const lines: string[] = []
  const prefix = '- 动作：'
  for (const group of groups) {
    const room = Math.max(1, MAX_OPS_LINE_CHARS - prefix.length)
    lines.push(prefix + shorten(opGroupText(group), room))
  }
  return lines
}

export class ToolAnchorBuilder {
  private pending: PendingOp[] = []
  private readonly pendingByCallId = new Map<string, PendingOp>()
  private readonly activeReads = new Map<string, { seq: number; filePath?: string; display: string }>()
  private rawReads = 0
  private actionLinesEmitted = 0
  private omittedActionCount = 0
  private readonly nestedTotal = new Map<string, number>()
  private readonly nestedReadOnly = new Map<string, number>()
  private readonly nestedNonReadOnly = new Map<string, number>()
  private readonly nestedReadKeys = new Map<string, string[]>()
  private finished = false

  observeCall(observation: ToolCallObservation): void {
    const args = parseToolArgs(observation.arguments)
    const nestedRoot = observation.rootCallId
    if (nestedRoot !== undefined) {
      this.nestedTotal.set(nestedRoot, (this.nestedTotal.get(nestedRoot) ?? 0) + 1)
    }
    if (MESSAGE_TOOLS.has(observation.name) || observation.name === 'skill') {
      // These are represented as dedicated transcript entries, not actions.
      // A nested one is still evidence that an enclosing executor was not
      // purely a read-only exploration.
      if (nestedRoot !== undefined) {
        this.nestedNonReadOnly.set(nestedRoot, (this.nestedNonReadOnly.get(nestedRoot) ?? 0) + 1)
      }
      return
    }
    const readOnly = observation.readOnly
      ?? (isReadOnlyToolName(observation.name) || isReadOnlyActionArgs(args))
    if (readOnly) {
      this.rawReads += 1
      if (nestedRoot !== undefined) {
        this.nestedReadOnly.set(nestedRoot, (this.nestedReadOnly.get(nestedRoot) ?? 0) + 1)
      }
      const read = readRecordOf(observation.name, args)
      this.activeReads.set(read.key, { seq: observation.seq, ...(read.filePath === undefined ? {} : { filePath: read.filePath }), display: read.display })
      if (nestedRoot !== undefined) {
        const keys = this.nestedReadKeys.get(nestedRoot) ?? []
        keys.push(read.key)
        this.nestedReadKeys.set(nestedRoot, keys)
      }
      return
    }
    if (nestedRoot !== undefined) {
      this.nestedNonReadOnly.set(nestedRoot, (this.nestedNonReadOnly.get(nestedRoot) ?? 0) + 1)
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
    const description = nonEmptyString(args.description)
    const op: PendingOp = {
      seq: observation.seq,
      ...(observation.callId === undefined ? {} : { callId: observation.callId }),
      ...(nestedRoot === undefined ? {} : { rootCallId: nestedRoot }),
      tool: observation.name,
      signature: signatureOf(observation.name, args),
      ...(mergeKey === undefined ? {} : { mergeKey }),
      ...(mergePath === undefined ? {} : { fileBase: observation.name + ' ' + basenameOf(mergePath) }),
      ...(isReadOnlyExplorationDescription(description) ? { exploration: description as string } : {}),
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

  /** Flush accumulated non-read actions as operation-index bullets. */
  flushOps(): string[] {
    if (this.pending.length === 0) return []
    // A generic executor whose description promises exploration AND whose
    // nested PTC calls were all read-only is a read, not an action. It is
    // promoted out of 动作 and represented once in 已读 with the nested count.
    const convertedRoots = new Set<string>()
    for (const op of this.pending) {
      if (op.rootCallId !== undefined || op.callId === undefined || op.exploration === undefined) continue
      const total = this.nestedTotal.get(op.callId) ?? 0
      const nonReadOnly = this.nestedNonReadOnly.get(op.callId) ?? 0
      if (total <= 0 || nonReadOnly > 0) continue
      convertedRoots.add(op.callId)
      this.rawReads += 1
      const nested = this.nestedReadOnly.get(op.callId) ?? total
      for (const key of this.nestedReadKeys.get(op.callId) ?? []) this.activeReads.delete(key)
      const display = op.tool + ': ' + shorten(op.exploration, 120) + '（' + String(nested) + ' 次只读子调用）'
      this.activeReads.set('exploration:' + op.callId, { seq: op.seq, display })
    }
    const remainingPending = convertedRoots.size === 0
      ? this.pending
      : this.pending.filter(op => op.callId === undefined || !convertedRoots.has(op.callId))
    if (remainingPending.length === 0) {
      this.pending = []
      this.pendingByCallId.clear()
      this.clearNestedCounters()
      return []
    }
    const groups: GroupedOp[] = []
    const byKey = new Map<string, GroupedOp>()
    for (const op of remainingPending) {
      const key = op.mergeKey !== undefined
        ? 'file\u0000' + op.mergeKey
        : 'sig\u0000' + op.tool + '\u0000' + op.signature + '\u0000' + (op.fileBase ?? '')
      const existing = byKey.get(key)
      if (existing !== undefined) {
        existing.count += 1
        existing.lastSeq = op.seq
        existing.outcome = op.outcome
        if (op.outcome === 'fail') existing.failedCount += 1
      } else {
        const group: GroupedOp = {
          tool: op.tool,
          signature: op.signature,
          ...(op.mergeKey === undefined ? {} : { mergeKey: op.mergeKey }),
          ...(op.fileBase === undefined ? {} : { fileBase: op.fileBase }),
          firstSeq: op.seq,
          lastSeq: op.seq,
          count: 1,
          outcome: op.outcome,
          failedCount: op.outcome === 'fail' ? 1 : 0,
        }
        byKey.set(key, group)
        groups.push(group)
      }
    }
    this.pending = []
    this.pendingByCallId.clear()
    this.clearNestedCounters()
    const room = Math.max(0, MAX_ACTION_LINES_PER_TURN - this.actionLinesEmitted)
    const emitted = groups.slice(0, room)
    this.actionLinesEmitted += emitted.length
    this.omittedActionCount += groups.length - emitted.length
    return makeOpsLines(emitted)
  }

  private clearNestedCounters(): void {
    this.nestedTotal.clear()
    this.nestedReadOnly.clear()
    this.nestedNonReadOnly.clear()
    this.nestedReadKeys.clear()
  }

  /** Force the final action flush and append deduped `- 已读：` bullets. */
  finish(): ToolAnchorFinish {
    if (this.finished) return { lines: [], rawReads: this.rawReads, retainedReads: this.activeReads.size }
    this.finished = true
    const lines = this.flushOps()
    if (this.omittedActionCount > 0) {
      lines.push('- 其余 ' + String(this.omittedActionCount) + ' 条常规查询已省略')
    }
    const reads = [...this.activeReads.values()].sort((a, b) => a.seq - b.seq)
    for (const read of reads) {
      lines.push('- 已读：' + read.display)
    }
    return { lines, rawReads: this.rawReads, retainedReads: reads.length }
  }
}
