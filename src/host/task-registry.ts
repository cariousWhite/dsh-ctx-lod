/** Weak per-session registry connecting background workers to ctx_recall status. */
import type { Session } from '@deepseek-ai/dsh-session'
import type { BackgroundBakeTask } from '../types.js'

type Provider = () => readonly BackgroundBakeTask[]

const providers = new WeakMap<object, Set<Provider>>()

/** Register one read-only status provider for a session object (idempotent per closure). */
export function registerBackgroundTaskProvider(session: Session, provider: Provider): void {
  const key = session as unknown as object
  let set = providers.get(key)
  if (set === undefined) {
    set = new Set()
    providers.set(key, set)
  }
  set.add(provider)
}

/** Read the merged memory-only status snapshot without side effects. */
export function backgroundTasksOf(session: Pick<Session, 'id'>): readonly BackgroundBakeTask[] {
  const key = session as unknown as object
  const set = providers.get(key)
  if (set === undefined) return []
  const merged = new Map<string, BackgroundBakeTask>()
  for (const provider of set) {
    try {
      const tasks = provider()
      if (!Array.isArray(tasks)) continue
      for (const task of tasks) merged.set(task.kind + '\0' + task.key, task)
    } catch {
      // One broken status provider must never break recall.
    }
  }
  return [...merged.values()]
}
