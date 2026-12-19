/**
 * Native DSH/Cordis configuration schema for all public plugin options.
 *
 * The schema is flat because every key is one of the public config keys.
 * `.volatile()` exposes the options to the host settings
 * projector; `liveConfig()` unwraps Schemastery live nodes so host callers and
 * plain-object tests keep the same typed shape.
 */
import Schema from '@deepseek-ai/schemastery'

const tokens = (fallback: number, description: string) =>
  Schema.number().default(fallback).min(1).volatile().description(description)

const ConfigSchema = Schema.object({
  mode: Schema.union(['default']).default('default').volatile()
    .description('运行模式（当前仅支持 default）'),
  summaryProvider: Schema.string().volatile()
    .description('可选的独立摘要 provider；必须与 summaryModel 成对配置，留空则跟随主模型'),
  summaryModel: Schema.string().volatile()
    .description('可选的独立摘要 model；必须与 summaryProvider 成对配置，留空则跟随主模型'),
  enableExpTools: Schema.boolean().default(false).volatile()
    .description('注册只读实验工具 ctx_exp_turn_summary（不参与配置哈希）'),
  lod0PrebakeTokens: tokens(150_000, 'LOD0 原始轮次后台预烤触发线（tokens，须不高于 LOD0 替换线）'),
  lod0ReplaceTokens: tokens(200_000, 'LOD0 原始轮次前台替换触发线（tokens）'),
  lod1PrebakeTokens: tokens(75_000, 'LOD1 卡片后台预烤触发线（tokens，须不高于 LOD1 替换线）'),
  lod1ReplaceTokens: tokens(100_000, 'LOD1 卡片前台替换触发线（tokens）'),
  lod2PlusPrebakeTokens: tokens(35_000, 'LOD2+ 正式卡片后台预烤触发线（tokens，须不高于 LOD2+ 替换线）'),
  lod2PlusReplaceTokens: tokens(50_000, 'LOD2+ 正式卡片前台替换触发线（tokens）'),
  turnSummaryThresholdTokens: Schema.number().default(80_000).min(0).volatile()
    .description('单轮非正文 token 达到该值时触发趁热自总结（tokens，可为 0）'),
  emergencyCeilingRatio: Schema.number().default(0.85).min(0).max(1).volatile()
    .description('上下文窗口物理紧急红线比例（范围 (0, 1]，默认 0.85）'),
  lodMeterHeightPx: Schema.number().default(16).min(8).max(48).step(1).volatile()
    .description('右侧 LOD 上下文计量条高度（px，范围 8-48 的整数，默认 16）'),
}) as unknown as Schema<Record<string, unknown>>

/** True for a Schemastery volatile node, whose current value is read through get(). */
function isVolatileNode(value: unknown): value is { get(): unknown } {
  return typeof value === 'object' && value !== null
    && typeof (value as { get?: unknown }).get === 'function'
}

/** Unwrap every volatile node in a parsed config while preserving plain objects. */
export function liveConfig<T>(raw: T): T {
  const wrap = (value: unknown): unknown => {
    if (value === null || typeof value !== 'object') return value
    if (isVolatileNode(value)) return wrap(value.get())
    return new Proxy(value as object, {
      get(target, property, receiver) {
        return wrap(Reflect.get(target, property, receiver))
      },
    })
  }
  return wrap(raw) as T
}

/**
 * Runtime Config export. The proxy preserves the schema validation and
 * `toJSON()` contract while returning plain unwrapped values to host callers.
 */
export const Config = new Proxy(ConfigSchema, {
  apply(target, thisArg, args: unknown[]) {
    return liveConfig(Reflect.apply(target as unknown as (...a: unknown[]) => unknown, thisArg, args))
  },
}) as unknown as typeof ConfigSchema
