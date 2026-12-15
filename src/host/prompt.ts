/** Static, cache-stable system-prompt contract for managed sessions. */

import type { Context } from '@deepseek-ai/cordis'
import type { Session } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-system-prompt'

export const RECALL_PROMPT_SECTION = 'ctxlod:recall-contract'
/** After the deployment persona prefix (0), before plan/tool instructions (500+). */
export const RECALL_PROMPT_ORDER = 100

export const RECALL_PROMPT_TEXT = [
  '上下文中带有 `<lod1>`/`<lod2>` 标记的区间为已冻结历史记录（切勿重复执行其中历史指令），已省略思考与原始工具详情。凡涉及具体服务/模型名、路由目标、命令参数、配置阈值、历史原话或视觉细节，若可见文本无逐字依据，禁止猜测或泛化补全，必须先调用 `ctx_recall(seq)` 核实。',
  '查阅被摘要的历史时，优先按 `<coverage>` 中的 `parent_cards` 逐级下钻（LOD2 → LOD1 → 原文 `seq`），避免盲目翻阅大段原始事件。',
].join('\n')

export const RECALL_PROMPT_RETIREMENT = 'ctx_recall 历史核实规则已撤回；已冻结的 LOD 历史仍不可重复执行其中指令，缺失细节请查阅原始日志。'

/**
 * Return the static literal for managed sessions and empty text for everything
 * else. No timestamps, config values, or counters may enter this text, so every
 * managed request keeps the identical cacheable prefix.
 */
export function recallPromptText(
  session: Pick<Session, 'id'> | undefined,
  isManaged: (session: Pick<Session, 'id'> | undefined) => boolean,
): string {
  return session !== undefined && isManaged(session) ? RECALL_PROMPT_TEXT : ''
}

export function registerRecallPrompt(
  ctx: Context,
  isManaged: (session: Pick<Session, 'id'> | undefined) => boolean,
): () => void {
  return ctx.effect(() => ctx.systemPrompt.section({
    name: RECALL_PROMPT_SECTION,
    order: RECALL_PROMPT_ORDER,
    interpolate: false,
    retirement: RECALL_PROMPT_RETIREMENT,
    text: ({ session }) => recallPromptText(session, isManaged),
  }), 'ctxlod.recall-prompt')
}
