/*
 * Client contributions for dsh-ctx-lod: its visual configuration page, the
 * user-visible receipt for every formal context fold, and the read-only LOD
 * accounting shown in the right-hand Session panel.
 *
 * DSH passes only `{ view: 'page' }` to `plugins.bundle.config`; the page
 * resolves the plugin's form through the supported `configForms` service.
 * Editing uses that form's `mutate` API, so the host validates and persists
 * every change through the normal settings pipeline.
 *
 * Fold receipts are a separate, read-only conversation projection. They come
 * only from already-persisted ctxlod surface replacements and never write an
 * event, alter a model-visible card, or enter the prompt.
 */
window.__ModuleLoader__.load({
  id: 'dsh-ctx-lod',
  factory(require) {
    const React = require('react')
    const h = React.createElement
    const NS = 'ctxlod'

    const GROUPS = [
      {
        title: '核心配额与模型组',
        fields: [
          { key: 'mode', label: '运行模式', kind: 'select', options: ['default'], hint: '当前仅支持 default', fallback: 'default' },
          { key: 'summaryProvider', label: '摘要 Provider', kind: 'text', hint: '独立摘要路由；须与摘要 Model 成对填写或成对留空' },
          { key: 'summaryModel', label: '摘要 Model', kind: 'text', hint: '独立摘要路由；须与摘要 Provider 成对填写或成对留空' },
          { key: 'lod0PrebakeTokens', label: 'LOD0 预烤触发线（tokens）', kind: 'number', min: 0, hint: '默认 150000；须不高于 LOD0 替换线' },
          { key: 'lod0ReplaceTokens', label: 'LOD0 替换触发线（tokens）', kind: 'number', min: 0, hint: '默认 200000；须不低于 LOD0 预烤线' },
          { key: 'lod1PrebakeTokens', label: 'LOD1 预烤触发线（tokens）', kind: 'number', min: 0, hint: '默认 75000；须不高于 LOD1 替换线' },
          { key: 'lod1ReplaceTokens', label: 'LOD1 替换触发线（tokens）', kind: 'number', min: 0, hint: '默认 100000；须不低于 LOD1 预烤线' },
          { key: 'lod2PlusPrebakeTokens', label: 'LOD2+ 预烤触发线（tokens）', kind: 'number', min: 0, hint: '默认 35000；须不高于 LOD2+ 替换线' },
          { key: 'lod2PlusReplaceTokens', label: 'LOD2+ 替换触发线（tokens）', kind: 'number', min: 0, hint: '默认 50000；须不低于 LOD2+ 预烤线' },
        ],
      },
      {
        title: '高级与实验开关组',
        fields: [
          { key: 'turnSummaryThresholdTokens', label: '自总结阈值（tokens）', kind: 'number', min: 0, hint: '默认 80000；非正文达到该值时触发趁热自总结' },
          { key: 'emergencyCeilingRatio', label: '物理紧急红线比例', kind: 'number', min: 0, max: 1, hint: '范围 (0, 1]，默认 0.85' },
          { key: 'enableExpTools', label: '启用实验工具', kind: 'boolean', hint: '注册只读 ctx_exp_turn_summary；不参与配置哈希' },
          { key: 'lodMeterHeightPx', label: 'LOD 计量条高度（px）', kind: 'number', min: 8, max: 48, step: 1, integer: true, hint: '8–48 的整数，默认 16；仅影响右侧 LOD 上下文计量条，保存后即时生效' },
        ],
      },
    ]
    const FIELDS = GROUPS.flatMap(group => group.fields)
    const PAIRS = [
      { pre: 'lod0PrebakeTokens', replace: 'lod0ReplaceTokens', preDefault: 150000, replaceDefault: 200000 },
      { pre: 'lod1PrebakeTokens', replace: 'lod1ReplaceTokens', preDefault: 75000, replaceDefault: 100000 },
      { pre: 'lod2PlusPrebakeTokens', replace: 'lod2PlusReplaceTokens', preDefault: 35000, replaceDefault: 50000 },
    ]

    let forms = null
    const listeners = new Set()
    const setForms = (value) => {
      if (forms === value) return
      forms = value
      for (const listener of listeners) listener()
    }
    const subscribeForms = (listener) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    }

    const style = {
      wrap: { display: 'flex', flexDirection: 'column', gap: '20px', maxWidth: '760px', color: 'inherit' },
      group: { display: 'flex', flexDirection: 'column', gap: '10px' },
      title: { fontSize: '14px', fontWeight: 600 },
      row: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '18px' },
      labels: { display: 'flex', flexDirection: 'column', gap: '3px', minWidth: 0 },
      name: { fontSize: '13px' },
      key: { fontSize: '11px', opacity: 0.55 },
      hint: { fontSize: '11px', opacity: 0.68, lineHeight: 1.45 },
      input: { width: '190px', padding: '5px 8px', fontSize: '13px' },
      bar: { display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' },
      button: { padding: '6px 16px', fontSize: '13px', cursor: 'pointer' },
      link: { padding: '5px 10px', fontSize: '13px', cursor: 'pointer' },
      error: { fontSize: '12px', color: '#d9534f' },
      ok: { fontSize: '12px', color: '#3c9a5f' },
      receipt: {
        display: 'flex', flexDirection: 'column', gap: '5px', boxSizing: 'border-box',
        margin: '6px 0', padding: '10px 14px', lineHeight: 1.55, overflowWrap: 'anywhere',
        borderRadius: '8px', border: '1px solid var(--dsw-alias-border-l1)',
        borderLeft: '3px solid var(--dsw-alias-brand-primary)',
        background: 'var(--dsw-alias-bg-layer-1)', color: 'var(--dsw-alias-label-primary)',
      },
      receiptHead: { display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' },
      receiptTitle: {
        fontSize: '13px', fontWeight: 650, letterSpacing: '0.01em',
        color: 'var(--dsw-alias-brand-primary)',
      },
      receiptScope: {
        marginLeft: 'auto', fontSize: '11px', color: 'var(--dsw-alias-label-secondary)',
      },
      receiptBody: { fontSize: '13px', fontVariantNumeric: 'tabular-nums' },
      lodPanel: { display: 'flex', flexDirection: 'column', gap: '6px', padding: '2px 4px 4px', minWidth: 0 },
      lodCard: {
        boxSizing: 'border-box', minWidth: 0, padding: '9px 10px', borderRadius: '10px',
        border: '1px solid var(--dsw-alias-border-l2, var(--dsw-alias-border-l1))',
        background: 'var(--dsw-alias-bg-layer-1)', color: 'var(--dsw-alias-label-primary)',
      },
      lodTitle: {
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px',
        marginBottom: '8px', fontSize: '13px', lineHeight: '18px', fontWeight: 600,
      },
      lodTitleSub: { fontSize: '11px', fontWeight: 400, color: 'var(--dsw-alias-label-secondary)' },
      lodBody: { display: 'flex', flexDirection: 'column', minWidth: 0 },
      lodTotalRow: {
        display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', gap: '5px',
        minWidth: 0, marginBottom: '8px',
      },
      lodTotalValue: {
        fontSize: '20px', lineHeight: '24px', fontWeight: 700, fontVariantNumeric: 'tabular-nums',
      },
      lodTotalSuffix: { fontSize: '12px', color: 'var(--dsw-alias-label-secondary)' },
      lodPercent: {
        display: 'inline-flex', alignItems: 'baseline', gap: '4px', marginLeft: 'auto',
        fontSize: '11px', color: 'var(--dsw-alias-label-secondary)',
      },
      lodPercentValue: {
        fontSize: '20px', lineHeight: '24px', fontWeight: 700,
        color: 'var(--dsw-alias-label-primary)', fontVariantNumeric: 'tabular-nums',
      },
      lodMeterWrap: { position: 'relative', width: '100%', minWidth: 0 },
      lodMeter: {
        position: 'relative', display: 'flex', width: '100%', height: '16px',
        overflow: 'hidden', borderRadius: '5px',
        background: 'color-mix(in srgb, var(--color-neutral-500) 24%, transparent)',
      },
      lodSegment: {
        position: 'absolute', top: 0, bottom: 0, height: '100%',
        transition: 'opacity 0.2s ease, filter 0.2s ease',
      },
      lodTip: {
        position: 'absolute', bottom: 'calc(100% + 6px)', zIndex: 5, boxSizing: 'border-box',
        width: 'max-content', maxWidth: 'min(220px, calc(100% - 8px))',
        transform: 'translateX(-50%)', pointerEvents: 'none',
        padding: '6px 10px', borderRadius: '6px',
        border: '1px solid var(--dsw-alias-border-l1)',
        background: 'var(--dsw-alias-bg-layer-2)', color: 'var(--dsw-alias-label-primary)',
        boxShadow: 'var(--dsw-shadow-lv3, 0 2px 8px rgba(0, 0, 0, 0.18))',
        fontSize: '12px', lineHeight: 1.5,
      },
      lodTipHead: { display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 600 },
      lodTipDot: { width: '8px', height: '8px', borderRadius: '2px', flex: 'none', display: 'inline-block' },
      lodTipFigure: { fontVariantNumeric: 'tabular-nums' },
      lodTipNote: { color: 'var(--dsw-alias-label-secondary)', fontSize: '11px' },
      lodLegend: {
        display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(132px, 1fr))',
        gap: '4px 10px', marginTop: '8px',
      },
      lodChip: {
        display: 'flex', alignItems: 'center', gap: '5px', minWidth: 0, padding: '1px 5px',
        border: 0, borderRadius: '6px', background: 'transparent', color: 'var(--dsw-alias-label-primary)',
        cursor: 'pointer', font: 'inherit', fontSize: '11px', lineHeight: '18px',
        transition: 'background-color 0.2s ease',
      },
      lodChipDot: { width: '8px', height: '8px', borderRadius: '2px', flex: 'none', display: 'inline-block' },
      lodChipLabel: { minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontWeight: 600 },
      lodChipNums: {
        display: 'inline-flex', alignItems: 'baseline', gap: '4px', marginLeft: 'auto',
        whiteSpace: 'nowrap', flex: 'none', fontVariantNumeric: 'tabular-nums',
      },
      lodChipPct: { color: 'var(--dsw-alias-label-secondary)', fontStyle: 'normal' },
    }

    function shapeOf(form) {
      if (form === null || typeof form !== 'object') return 'none'
      if (typeof form.subscribe === 'function' && typeof form.getSnapshot === 'function') return 'store'
      if (typeof form.mutate === 'function' && form.state !== undefined) return 'page'
      return 'none'
    }

    function validate(key, value) {
      const field = FIELDS.find(item => item.key === key)
      if (field === undefined || value === undefined) return null
      if (field.kind === 'boolean') return null
      if (field.kind === 'text' || field.kind === 'select') return null
      if (typeof value !== 'number' || !Number.isFinite(value)) return '必须是有限数字'
      if (field.integer === true && !Number.isInteger(value)) return '必须是整数'
      if (field.min !== undefined && value < field.min) return '必须不小于 ' + String(field.min)
      if (field.max !== undefined && value > field.max) return '必须不大于 ' + String(field.max)
      // The turn-summary threshold explicitly supports 0; every other numeric
      // field is strictly positive (the ratio also has separately bounded max).
      if (key !== 'turnSummaryThresholdTokens' && value <= 0) return '必须大于 0'
      return null
    }

    function validateAll(values) {
      for (const field of FIELDS) {
        const error = validate(field.key, values[field.key])
        if (error !== null) return field.label + '：' + error
      }
      const provider = typeof values.summaryProvider === 'string' ? values.summaryProvider.trim() : ''
      const model = typeof values.summaryModel === 'string' ? values.summaryModel.trim() : ''
      if ((provider.length === 0) !== (model.length === 0)) return '摘要 Provider 与摘要 Model 必须成对填写或成对留空'
      for (const pair of PAIRS) {
        // An omitted field will use its schema default after reload. Compare
        // against that default rather than skipping the pair check entirely.
        const pre = typeof values[pair.pre] === 'number' ? values[pair.pre] : pair.preDefault
        const replace = typeof values[pair.replace] === 'number' ? values[pair.replace] : pair.replaceDefault
        if (pre > replace) {
          return pair.pre + ' 不得大于 ' + pair.replace
        }
      }
      return null
    }

    function Field(props) {
      const { field, raw, stored, disabled, onChange } = props
      const dirty = raw !== undefined
      const shown = raw !== undefined ? raw : stored
      let control
      if (field.kind === 'boolean') {
        control = h('input', {
          type: 'checkbox', name: field.key, checked: shown === true, disabled,
          onChange: event => onChange(field.key, event.target.checked),
        })
      } else if (field.kind === 'select') {
        control = h('select', {
          name: field.key, style: style.input, value: shown === undefined ? field.fallback : String(shown), disabled,
          onChange: event => onChange(field.key, event.target.value),
        }, (field.options || []).map(option => h('option', { key: option, value: option }, option)))
      } else {
        control = h('input', {
          type: field.kind === 'number' ? 'number' : 'text', name: field.key,
          style: style.input, value: shown === undefined ? '' : String(shown), disabled,
          placeholder: field.kind === 'text' ? '留空跟随主模型' : undefined,
          min: field.kind === 'number' ? field.min : undefined,
          max: field.kind === 'number' ? field.max : undefined,
          step: field.kind === 'number' ? field.step : undefined,
          onChange: event => onChange(field.key, event.target.value),
        })
      }
      return h('div', { key: field.key, style: style.row },
        h('div', { style: style.labels },
          h('span', { style: { ...style.name, fontWeight: dirty ? 600 : 400 } }, field.label),
          field.hint ? h('span', { style: style.hint }, field.hint) : null,
          h('span', { style: style.key }, field.key)),
        control)
    }

    function ConfigView(props) {
      const { snapshot, mutate } = props
      const [draft, setDraft] = React.useState({})
      const [status, setStatus] = React.useState(null)
      const [saving, setSaving] = React.useState(false)
      const value = snapshot && snapshot.value && typeof snapshot.value === 'object' ? snapshot.value : {}
      const writable = !snapshot || snapshot.writable !== false
      const onChange = (key, raw) => {
        setStatus(null)
        setDraft(current => ({ ...current, [key]: raw }))
      }
      const values = { ...value }
      for (const field of FIELDS) {
        if (draft[field.key] === undefined) continue
        const raw = draft[field.key]
        if (field.kind === 'number') {
          const text = String(raw).trim()
          if (text === '') delete values[field.key]
          else values[field.key] = Number(text)
        } else if (field.kind === 'boolean') values[field.key] = raw === true
        else values[field.key] = String(raw).trim() === '' ? undefined : String(raw)
      }
      const validation = validateAll(values)
      const dirtyKeys = Object.keys(draft)
      const save = async () => {
        if (validation !== null || dirtyKeys.length === 0 || saving || !writable) return
        setSaving(true)
        try {
          const ops = dirtyKeys.map(key => {
            const field = FIELDS.find(item => item.key === key)
            const raw = draft[key]
            if (field && (field.kind === 'text' || field.kind === 'select')) {
              const text = String(raw ?? '').trim()
              return text.length === 0
                ? { op: 'unset', path: [key] }
                : { op: 'set', path: [key], value: text }
            }
            if (raw === '' || String(raw).trim() === '') return { op: 'unset', path: [key] }
            if (field && field.kind === 'number') return { op: 'set', path: [key], value: Number(raw) }
            if (field && field.kind === 'boolean') return { op: 'set', path: [key], value: raw === true }
            return { op: 'set', path: [key], value: String(raw).trim() }
          })
          const accepted = await mutate(ops, snapshot && snapshot.revision)
          if (accepted === false) setStatus({ ok: false, text: '保存被拒绝：配置不合法、只读或已被外部修改' })
          else {
            setDraft({})
            setStatus({ ok: true, text: '已保存；计量条高度即时生效，其余配置将在插件重新加载后生效' })
          }
        } catch (error) {
          setStatus({ ok: false, text: '保存失败：' + String(error) })
        } finally {
          setSaving(false)
        }
      }
      return h('div', { style: style.wrap },
        writable ? null : h('p', { style: style.error }, '当前 profile 的配置文件不接受写入，控件已禁用。'),
        GROUPS.map(group => h('section', { key: group.title, style: style.group },
          h('strong', { style: style.title }, group.title),
          group.fields.map(field => h(Field, {
            key: field.key, field, raw: draft[field.key], stored: value[field.key],
            disabled: !writable || saving, onChange,
          })))),
        h('div', { style: style.bar },
          h('button', { type: 'button', style: style.button, disabled: validation !== null || dirtyKeys.length === 0 || saving || !writable, onClick: save }, saving ? '保存中…' : '保存'),
          dirtyKeys.length > 0 ? h('button', { type: 'button', style: style.link, disabled: saving, onClick: () => { setDraft({}); setStatus(null) } }, '放弃改动') : null,
          validation !== null ? h('span', { style: style.error }, validation) : null,
          status !== null ? h('span', { style: status.ok ? style.ok : style.error }, status.text) : null))
    }

    function StorePage(props) {
      const form = props.form
      const subscribe = React.useCallback(listener => form.subscribe(listener), [form])
      const getSnapshot = React.useCallback(() => form.getSnapshot(), [form])
      const mutate = React.useCallback((ops, revision) => form.mutate(ops, revision), [form])
      const snapshot = React.useSyncExternalStore(subscribe, getSnapshot)
      return h(ConfigView, { snapshot, mutate })
    }

    function PagePage(props) {
      const form = props.form
      const mutate = React.useCallback((ops, revision) => form.mutate(ops, revision), [form])
      return h(ConfigView, { snapshot: form.state, mutate })
    }

    function BundleConfig(props) {
      // getSnapshot is deliberately pure. ConfigForms is an optional service;
      // ctx.inject below publishes late arrival/removal through this store.
      const service = React.useSyncExternalStore(subscribeForms, () => forms)
      let form = props && props.form !== undefined ? props.form : undefined
      if (form === undefined && service && typeof service.get === 'function') {
        try { form = service.get(NS) } catch { form = undefined }
      }
      const shape = shapeOf(form)
      if (shape === 'store') return h(StorePage, { form })
      if (shape === 'page') return h(PagePage, { form })
      return h('p', { style: style.hint }, '正在读取插件配置…')
    }

    /*
     * User-facing LOD accounting. Both presentations read the same rc4
     * Host projection and never touch Session events or model-visible text.
     */
    const LEDGER_PROJECTION_KEY = 'ctxlodLayers'
    const LAYER_COLORS = [
      'var(--color-blue-500)',
      'var(--color-orange-500)',
      'var(--color-purple-500)',
      'var(--color-teal-500)',
      'var(--color-amber-500)',
    ]
    const PROMPT_COLOR = 'var(--color-indigo-500)'
    const RAW_COLOR = 'var(--color-green-500)'
    const DEFAULT_METER_HEIGHT_PX = 16
    const MIN_METER_HEIGHT_PX = 8
    const MAX_METER_HEIGHT_PX = 48

    function finiteNumber(value, fallback) {
      return typeof value === 'number' && Number.isFinite(value) ? value : (fallback || 0)
    }

    function compactNumber(value, digits) {
      const text = value.toFixed(digits)
      return text.indexOf('.') < 0 ? text : text.replace(/\.?0+$/, '')
    }

    function formatTokens(value) {
      const tokens = Math.max(0, finiteNumber(value, 0))
      if (tokens >= 100000000) return compactNumber(tokens / 100000000, 2) + '亿'
      if (tokens >= 10000) return compactNumber(tokens / 10000, 1) + '万'
      if (tokens >= 1000) return compactNumber(tokens / 1000, 1) + '千'
      return String(Math.round(tokens))
    }

    function formatWindowTokens(value) {
      const tokens = Math.max(0, finiteNumber(value, 0))
      if (tokens >= 1000000) return compactNumber(tokens / 1000000, 2) + 'm'
      return formatTokens(tokens)
    }

    function occupancyPercent(tokens, contextWindow) {
      if (!(contextWindow > 0)) return undefined
      const percent = Math.max(0, tokens / contextWindow * 100)
      return compactNumber(percent, 1) + '%'
    }

    function normalizeMeterHeightPx(value) {
      const number = finiteNumber(value, DEFAULT_METER_HEIGHT_PX)
      return Math.max(MIN_METER_HEIGHT_PX, Math.min(MAX_METER_HEIGHT_PX, Math.round(number)))
    }

    function layerColor(level) {
      return LAYER_COLORS[(Math.max(1, Math.abs(Math.round(level))) - 1) % LAYER_COLORS.length]
    }

    function meterColor(segment) {
      if (segment.meter === 'prompt') return PROMPT_COLOR
      if (segment.meter === 'raw') return RAW_COLOR
      return layerColor(segment.layer)
    }

    function normalizeLedger(raw) {
      if (raw === null || typeof raw !== 'object' || raw.version !== 1
        || !Array.isArray(raw.layers) || !Array.isArray(raw.meterSegments)) return null
      const totalTokens = finiteNumber(raw.totalTokens, -1)
      if (totalTokens < 0) return null
      const contextWindow = finiteNumber(raw.contextWindow, 0) > 0 ? finiteNumber(raw.contextWindow, 0) : undefined
      const meterSegments = []
      for (const rawSegment of raw.meterSegments) {
        if (rawSegment === null || typeof rawSegment !== 'object') continue
        const key = typeof rawSegment.key === 'string' ? rawSegment.key.trim() : ''
        const meter = rawSegment.meter
        const tokens = finiteNumber(rawSegment.tokens, -1)
        const layer = finiteNumber(rawSegment.layer, -1)
        const count = finiteNumber(rawSegment.count, -1)
        const interimCount = finiteNumber(rawSegment.interimCount, -1)
        if (key.length === 0 || (meter !== 'prompt' && meter !== 'raw' && meter !== 'lod')
          || tokens < 0 || !Number.isInteger(layer) || layer < 0
          || (meter === 'lod' && layer < 1)
          || !Number.isInteger(count) || count < 0 || !Number.isInteger(interimCount) || interimCount < 0) continue
        meterSegments.push({
          key,
          meter,
          layer,
          tokens,
          count,
          interimCount,
          ...(typeof rawSegment.firstId === 'string' && rawSegment.firstId.length > 0
            ? { firstId: rawSegment.firstId } : {}),
          ...(typeof rawSegment.lastId === 'string' && rawSegment.lastId.length > 0
            ? { lastId: rawSegment.lastId } : {}),
        })
      }
      // Older projections predate the explicit prompt/raw/lod classification.
      // Hide instead of drawing a misleading empty composition.
      if (raw.meterSegments.length > 0 && meterSegments.length === 0) return null
      const layers = []
      for (const layer of raw.layers) {
        if (layer === null || typeof layer !== 'object') continue
        const level = finiteNumber(layer.level, -1)
        const tokens = finiteNumber(layer.tokens, -1)
        if (!Number.isInteger(level) || level < 0 || tokens < 0) continue
        const cards = []
        if (Array.isArray(layer.cards)) {
          for (const card of layer.cards) {
            if (card === null || typeof card !== 'object') continue
            const cardTokens = finiteNumber(card.tokens, -1)
            if (cardTokens < 0) continue
            cards.push({
              id: typeof card.id === 'string' && card.id.length > 0 ? card.id : 'L' + String(level),
              seq: finiteNumber(card.seq, 0),
              tokens: cardTokens,
              rawTokens: Math.max(0, finiteNumber(card.rawTokens, 0)),
              ...(card.interim === true ? { interim: true } : {}),
            })
          }
        }
        layers.push({
          level,
          tokens,
          count: Math.max(0, Math.round(finiteNumber(layer.count, cards.length))),
          interimCount: Math.max(0, Math.round(finiteNumber(layer.interimCount, 0))),
          rawTokens: Math.max(0, finiteNumber(layer.rawTokens, 0)),
          cards,
        })
      }
      return {
        version: 1,
        estimated: true,
        totalTokens,
        ...(contextWindow === undefined ? {} : { contextWindow }),
        systemTokens: Math.max(0, finiteNumber(raw.systemTokens, 0)),
        developerTokens: Math.max(0, finiteNumber(raw.developerTokens, 0)),
        toolsTokens: Math.max(0, finiteNumber(raw.toolsTokens, 0)),
        meterSegments,
        layers,
        archivedRawTokens: Math.max(0, finiteNumber(raw.archivedRawTokens, 0)),
        surfaceCardTokens: Math.max(0, finiteNumber(raw.surfaceCardTokens, 0)),
        savedTokens: Math.max(0, finiteNumber(raw.savedTokens, 0)),
        savedPercent: Math.max(0, Math.min(100, finiteNumber(raw.savedPercent, 0))),
      }
    }

    function meterSegmentLabel(segment) {
      if (segment.meter === 'prompt') return '系统提示词'
      if (segment.meter === 'raw') return '原文'
      if (segment.count === 1 && segment.firstId !== undefined) {
        return 'LOD' + String(segment.layer) + ' · ' + segment.firstId
          + (segment.interimCount === 1 ? '（阶段卡）' : '')
      }
      return 'LOD' + String(segment.layer) + ' · ' + String(segment.count) + ' 张归档卡'
        + (segment.interimCount > 0 ? '（含 ' + String(segment.interimCount) + ' 张阶段卡）' : '')
    }

    function meterLegendLabel(segment) {
      if (segment.meter === 'prompt') return '系统提示词'
      if (segment.meter === 'raw') return '原文'
      return 'LOD' + String(segment.layer)
    }

    function meterGroupKey(segment) {
      return segment.meter === 'lod' ? 'lod:' + String(segment.layer) : segment.meter
    }

    function ledgerSegments(ledger) {
      return ledger.meterSegments
        .filter(segment => segment.tokens > 0)
        .map(segment => ({
          ...segment,
          label: meterSegmentLabel(segment),
          legendLabel: meterLegendLabel(segment),
          group: meterGroupKey(segment),
          color: meterColor(segment),
        }))
    }

    function ledgerSeries(segments, usedTotal) {
      const grouped = new Map()
      for (const segment of segments) {
        let entry = grouped.get(segment.group)
        if (entry === undefined) {
          entry = {
            key: segment.group,
            label: segment.legendLabel,
            color: segment.color,
            tokens: 0,
          }
          grouped.set(segment.group, entry)
        }
        entry.tokens += segment.tokens
      }
      return [...grouped.values()].map(entry => ({
        ...entry,
        percent: usedTotal > 0 ? Math.round(entry.tokens / usedTotal * 100) : 0,
      }))
    }

    /*
     * Anchor only the *total* to the host's contextPressure. Never use the
     * host's contextBreakdown for our proportions: dsh-token-meter folds a
     * ctxlod replacement without a native compaction shadow-price claim as a
     * zero-delta event, so its message bucket permanently accumulates old
     * history. Our own ledger correctly removes the replaced nodes; scaling
     * its model-ordered segments to the host total preserves those LOD
     * weights while keeping the headline aligned with the official meter.
     * The solver's calibrated estimates remain untouched.
     */
    function anchoredLedger(ledger, pressure) {
      const pressureValue = pressure !== null && typeof pressure === 'object' ? pressure : null
      const projected = pressureValue !== null ? finiteNumber(pressureValue.projectedTokens, 0) : 0
      const fallback = pressureValue !== null ? finiteNumber(pressureValue.pressureTokens, 0) : 0
      const anchor = projected > 0 ? projected : fallback > 0 ? fallback : undefined
      const hostWindow = pressureValue !== null ? finiteNumber(pressureValue.contextWindow, 0) : 0
      const contextWindow = hostWindow > 0 ? hostWindow : ledger.contextWindow
      if (anchor === undefined) {
        return contextWindow === ledger.contextWindow ? ledger : { ...ledger, contextWindow }
      }
      const weights = ledger.meterSegments.map(segment => segment.tokens)
      const weightTotal = weights.reduce((sum, value) => sum + value, 0)
      if (!(weightTotal > 0)) return { ...ledger, totalTokens: anchor, contextWindow }
      const exact = weights.map(weight => weight / weightTotal * anchor)
      const scaled = exact.map(Math.floor)
      let remainder = Math.max(0, Math.round(anchor) - scaled.reduce((sum, value) => sum + value, 0))
      const order = exact.map((value, index) => ({ index, fraction: value - Math.floor(value) }))
        .sort((left, right) => right.fraction - left.fraction || left.index - right.index)
      for (let index = 0; index < order.length && remainder > 0; index += 1) {
        scaled[order[index].index] += 1
        remainder -= 1
      }
      return {
        ...ledger,
        totalTokens: anchor,
        contextWindow,
        meterSegments: ledger.meterSegments.map((segment, index) => ({
          ...segment,
          tokens: scaled[index],
        })),
      }
    }

    /*
     * The full track represents the used context, not the context window:
     * every segment is t / usedTotal, in exact model-visible order. Top-right
     * occupancy keeps the separate window denominator.
     */
    function LodLedgerBody(props) {
      const [hoverKey, setHoverKey] = React.useState(null)
      const ledger = normalizeLedger(props && props.ledger)
      if (ledger === null) return null
      const meterHeightPx = normalizeMeterHeightPx(props && props.meterHeightPx)
      const segments = ledgerSegments(ledger)
      const usedTotal = segments.reduce((sum, segment) => sum + segment.tokens, 0)
      const contextWindow = ledger.contextWindow
      let cursor = 0
      const placed = segments.map(segment => {
        const leftPct = cursor
        const rawWidthPct = usedTotal > 0 ? segment.tokens / usedTotal * 100 : 0
        const widthPct = Math.max(0, Math.min(100 - leftPct, rawWidthPct))
        cursor = leftPct + widthPct
        return {
          ...segment,
          leftPct,
          widthPct,
          centerPct: leftPct + widthPct / 2,
          shareUsed: usedTotal > 0 ? Math.round(segment.tokens / usedTotal * 100) : 0,
          windowShare: contextWindow !== undefined
            ? occupancyPercent(segment.tokens, contextWindow)
            : undefined,
        }
      })
      const series = ledgerSeries(placed, usedTotal)
      const active = hoverKey !== null && !String(hoverKey).startsWith('group:')
        ? (placed.find(segment => segment.key === hoverKey) || null)
        : null
      const occupancy = occupancyPercent(ledger.totalTokens, ledger.contextWindow)
      const segmentLabel = placed.map(segment =>
        segment.label + ' 约 ' + formatTokens(segment.tokens) + ' tokens'
        + '，占已用上下文 ' + segment.shareUsed + '%'
        + (segment.windowShare === undefined ? '' : '，占窗口 ' + segment.windowShare),
      ).join('；')
      const tipLeft = active === null ? 0 : Math.max(0, Math.min(100, active.centerPct))

      return h('div', { style: style.lodCard },
        h('div', { style: style.lodBody, 'data-ctxlod-ledger': '' },
          h('div', { style: style.lodTitle },
            h('span', null, '当前上下文'),
            h('span', { style: style.lodTitleSub }, 'LOD 分层')),
          h('div', { style: style.lodTotalRow },
            h('strong', { style: style.lodTotalValue }, formatTokens(ledger.totalTokens)),
            h('span', { style: style.lodTotalSuffix },
              contextWindow === undefined
                ? ' tokens · 窗口未知'
                : ' / ' + formatWindowTokens(contextWindow) + ' tokens'),
            h('span', { style: style.lodPercent },
              h('b', { style: style.lodPercentValue }, occupancy === undefined ? '—' : occupancy),
              '上下文已用')),
          h('div', { style: style.lodMeterWrap },
            h('div', {
              style: { ...style.lodMeter, height: String(meterHeightPx) + 'px' },
              'data-ctxlod-meter': '',
              role: 'group',
              'aria-label': placed.length === 0 ? '当前上下文占用为空' : '已用上下文构成：' + segmentLabel,
            }, placed.map(segment => {
              const highlighted = hoverKey !== null
                && (segment.key === hoverKey || 'group:' + segment.group === hoverKey)
              return h('div', {
                key: segment.key,
                'data-ctxlod-meter-seg': segment.key,
                role: 'img',
                tabIndex: 0,
                'aria-label': segment.label + ' 约 ' + formatTokens(segment.tokens) + ' tokens，占已用上下文 '
                  + segment.shareUsed + '%'
                  + (segment.windowShare === undefined ? '' : '，占窗口 ' + segment.windowShare),
                style: {
                  ...style.lodSegment,
                  left: segment.leftPct + '%',
                  width: segment.widthPct + '%',
                  background: segment.color,
                  opacity: hoverKey !== null && !highlighted ? 0.35 : 1,
                  filter: hoverKey !== null && highlighted ? 'brightness(1.18)' : undefined,
                },
                onMouseEnter: () => setHoverKey(segment.key),
                onMouseLeave: () => setHoverKey(current => current === segment.key ? null : current),
                onFocus: () => setHoverKey(segment.key),
                onBlur: () => setHoverKey(current => current === segment.key ? null : current),
              })
            })),
            active === null ? null : h('div', {
              style: {
                ...style.lodTip,
                // Keep the whole tooltip inside the panel even when it is
                // narrower than its 220px cap. Both bounds use the same
                // effective half-width as maxWidth.
                left: 'clamp(calc(min(220px, 100% - 8px) / 2), '
                  + tipLeft.toFixed(2) + '%, calc(100% - min(220px, 100% - 8px) / 2))',
              },
              role: 'tooltip',
              'data-ctxlod-meter-tip': active.key,
            },
            h('div', { style: style.lodTipHead },
              h('i', { style: { ...style.lodTipDot, background: active.color } }),
              active.label),
            h('div', { style: style.lodTipFigure }, '≈' + formatTokens(active.tokens) + ' tokens'),
            h('div', { style: style.lodTipNote },
              active.shareUsed + '% 占已用上下文'
              + (active.windowShare === undefined ? '' : ' · 占窗口 ' + active.windowShare)),
            active.meter === 'prompt'
              ? h('div', { style: style.lodTipNote }, '含工具定义与 Developer 指令')
              : null)),
          series.length === 0 ? null : h('div', {
            style: style.lodLegend,
            'data-ctxlod-legend': '',
          }, series.map(item => {
            const key = 'group:' + item.key
            const activeChip = hoverKey === key
            return h('button', {
              key: item.key,
              type: 'button',
              'data-ctxlod-legend-chip': item.key,
              'aria-label': item.label + ' 约 ' + formatTokens(item.tokens) + ' tokens，占已用上下文 '
                + item.percent + '%',
              style: {
                ...style.lodChip,
                background: activeChip ? 'var(--dsw-alias-interactive-bg-hover)' : 'transparent',
              },
              onMouseEnter: () => setHoverKey(key),
              onMouseLeave: () => setHoverKey(current => current === key ? null : current),
              onFocus: () => setHoverKey(key),
              onBlur: () => setHoverKey(current => current === key ? null : current),
            },
            h('i', { style: { ...style.lodChipDot, background: item.color } }),
            h('span', { style: style.lodChipLabel }, item.label),
            h('span', { style: style.lodChipNums },
              '≈' + formatTokens(item.tokens),
              h('em', { style: style.lodChipPct }, item.percent + '%')))
          }))))
    }

    const EMPTY_CONFIG_SNAPSHOT = { value: {}, writable: false, revision: 0 }

    /*
     * The meter height is display-only and lives on the already-supported
     * configForms store. Reading it here makes tuning immediate; all folding
     * policy fields still take effect only after the plugin is reloaded.
     */
    function useConfigFormSnapshot() {
      const service = React.useSyncExternalStore(subscribeForms, () => forms)
      let form
      if (service && typeof service.get === 'function') {
        try { form = service.get(NS) } catch { form = undefined }
      }
      const subscribe = React.useCallback(listener => {
        if (form && typeof form.subscribe === 'function') {
          const unsubscribe = form.subscribe(listener)
          return typeof unsubscribe === 'function' ? unsubscribe : () => {}
        }
        return () => {}
      }, [form])
      const getSnapshot = React.useCallback(() => {
        if (form && typeof form.getSnapshot === 'function') {
          try { return form.getSnapshot() } catch { return EMPTY_CONFIG_SNAPSHOT }
        }
        if (form && form.state !== undefined) return form.state
        return EMPTY_CONFIG_SNAPSHOT
      }, [form])
      return React.useSyncExternalStore(subscribe, getSnapshot)
    }

    /** Right-hand Session panel section, alongside DSH's built-in Environment section. */
    function LodPanelSection(props) {
      const config = useConfigFormSnapshot()
      const heightConfig = config && config.value && typeof config.value === 'object'
        ? config.value.lodMeterHeightPx
        : undefined
      const projector = typeof props.useProjection === 'function' ? props.useProjection : undefined
      const raw = projector === undefined ? undefined : projector(LEDGER_PROJECTION_KEY)
      const pressure = projector === undefined ? undefined : projector('contextPressure')
      const base = normalizeLedger(raw)
      const ledger = base === null ? null : anchoredLedger(base, pressure)
      if (ledger === null || ledger.totalTokens <= 0) return null
      return h('div', { style: style.lodPanel, 'data-ctxlod-panel': '' },
        h(LodLedgerBody, { ledger, meterHeightPx: heightConfig }))
    }

    const FOLD_RECEIPT_KIND = 'ctxlod-fold-receipt'
    const FOLD_TURN_INDEX_KIND = 'ctxlod-fold-turn-index'
    const FOLD_TURN_INDEX_ID = 'turns'
    // DSH sorts equal anchors by the Context key (kind + id) with
    // localeCompare. A fixed-width id keeps commit order numeric across digit
    // boundaries, so a parent committed after its child remains after it.
    const FOLD_RECEIPT_ID_WIDTH = 16
    // DSH's turn-tail node is anchored at turn/end + 0.1. A receipt for that
    // closed turn sits just after the footer, but still before the next turn.
    const FOLD_RECEIPT_AFTER_TAIL = 0.2
    const LOD_SOURCE_KIND = /^ctxlod-lod([1-9]\d*)$/

    function foldTurnNumberOf(event) {
      if (event === null || typeof event !== 'object') return undefined
      if (event.type !== 'turn/start' && event.type !== 'turn/end') return undefined
      const turn = Number(event.data && event.data.turn)
      return Number.isSafeInteger(turn) && turn >= 0 ? turn : undefined
    }

    /*
     * State-only companion projection. One context accumulates turn
     * boundaries so a receipt can find the covered turn's end using the
     * public backward reader. This is pure UI state: no session event is
     * written. DSH re-evaluates the receipt's start when this dependency
     * revises, so even an initially open turn gets its final footer anchor.
     *
     * Every boundary advertises `role: 'start'`. A paged window can begin at
     * turn/end (its turn/start is outside the loaded window); advertising that
     * first match as an update makes DSH throw before it can reach a later
     * turn/start. DSH treats later start-role matches of the same id as
     * updates, and a prepend that reveals an earlier boundary replays from it.
     */
    const foldTurnIndexDefinition = {
      kind: FOLD_TURN_INDEX_KIND,
      match(event) {
        return foldTurnNumberOf(event) === undefined
          ? null
          : { id: FOLD_TURN_INDEX_ID, role: 'start' }
      },
      start(_context, match) {
        const event = match.event
        const turn = foldTurnNumberOf(event)
        const seq = Number(event.seq)
        if (!Number.isSafeInteger(seq) || seq < 0 || turn === undefined) return { turns: [] }
        return {
          turns: [{
            turn,
            startSeq: seq,
            ...(event.type === 'turn/end' ? { endSeq: seq } : {}),
          }],
        }
      },
      update(context, match) {
        const event = match.event
        const state = context.state
        const turn = foldTurnNumberOf(event)
        const seq = Number(event.seq)
        if (state === null || typeof state !== 'object' || !Array.isArray(state.turns)
          || turn === undefined || !Number.isSafeInteger(seq) || seq < 0) return context.state
        if (event.type === 'turn/start') {
          if (state.turns.some(item => item && item.turn === turn)) return state
          return { turns: [...state.turns, { turn, startSeq: seq }] }
        }
        const index = state.turns.findIndex(item => item && item.turn === turn)
        if (index < 0) return { turns: [...state.turns, { turn, startSeq: seq, endSeq: seq }] }
        if (state.turns[index].endSeq === seq) return state
        return {
          turns: state.turns.map((item, at) => at === index ? { ...item, endSeq: seq } : item),
        }
      },
    }

    function receiptAnchorForTurn(reader, coverageMaxSeq, eventSeq) {
      if (reader === null || reader === undefined || typeof reader.previous !== 'function') return undefined
      let turnIndex
      try { turnIndex = reader.previous(FOLD_TURN_INDEX_KIND) } catch { return undefined }
      const turns = turnIndex && turnIndex.state && Array.isArray(turnIndex.state.turns)
        ? turnIndex.state.turns
        : []
      let endSeq
      for (const item of turns) {
        if (item === null || typeof item !== 'object') continue
        const start = Number(item.startSeq)
        const end = Number(item.endSeq)
        if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)) continue
        if (start > coverageMaxSeq || end < coverageMaxSeq) continue
        // A still-open turn has no footer to clear yet. Only use a closed
        // boundary that already existed when this receipt was committed.
        if (end >= eventSeq) continue
        if (endSeq === undefined || end > endSeq) endSeq = end
      }
      return endSeq === undefined ? undefined : endSeq + FOLD_RECEIPT_AFTER_TAIL
    }

    /*
     * Read only the durable receipt already attached to a formal replacement.
     * Sidecar bricks, prebake tasks, appended messages and unrelated notices
     * deliberately do not match.
     */
    function foldReceiptOf(event, reader) {
      if (event === null || typeof event !== 'object' || event.type !== 'user/message') return null
      const op = event.surfaceOp
      if (op === null || typeof op !== 'object' || op.op !== 'replace') return null
      const data = event.data
      const source = data !== null && typeof data === 'object' ? data.source : undefined
      if (source === null || typeof source !== 'object' || typeof source.kind !== 'string') return null
      const lod = LOD_SOURCE_KIND.exec(source.kind)
      const segment = source.kind === 'ctxlod-segment'
      if (lod === null && !segment) return null
      const level = segment ? 1 : Number(lod[1])
      if (!Number.isSafeInteger(level) || level < 1) return null
      const cardId = segment ? source.segmentId : source.cardId
      const id = typeof cardId === 'string' && cardId.trim().length > 0
        ? cardId.trim()
        : (segment ? 'S' : 'L' + String(level))
      const raw = typeof source.summary === 'string' ? source.summary.trim().replace(/\s+/g, ' ') : ''
      // Very old records could store a multi-paragraph model narrative in
      // `summary`; keep those historical rows compact without rewriting them.
      const summary = raw.length === 0
        ? id + ' · 上下文已归档'
        : raw.length > 320 ? raw.slice(0, 319) + '…' : raw
      const seq = Number(event.seq)
      if (!Number.isSafeInteger(seq) || seq < 0) return null
      // Find the covered turn first. Its closed footer (resolved through the
      // turn-index dependency above) gives the final anchor; a delayed fold
      // (L1-16 before L1-15) still lands by turn order rather than commit time.
      // Open turns and in-turn segments fall back to the covered range end.
      let coverageMaxSeq = seq
      let hasCoverage = false
      const coveredMaxSeq = Number(source.coveredMaxSeq)
      if (Number.isSafeInteger(coveredMaxSeq) && coveredMaxSeq >= 0 && coveredMaxSeq <= seq) {
        coverageMaxSeq = coveredMaxSeq
        hasCoverage = true
      }
      if (Array.isArray(source.sourceSpans)) {
        for (const span of source.sourceSpans) {
          if (!Array.isArray(span)) continue
          const coveredEnd = Number(span[1])
          if (Number.isSafeInteger(coveredEnd) && coveredEnd >= 0 && coveredEnd <= seq) {
            coverageMaxSeq = hasCoverage ? Math.max(coverageMaxSeq, coveredEnd) : coveredEnd
            hasCoverage = true
          }
        }
      }
      const anchorSeq = receiptAnchorForTurn(reader, coverageMaxSeq, seq) ?? coverageMaxSeq
      return { id, level, summary, seq, anchorSeq }
    }

    function matchFoldReceipt(event) {
      const receipt = foldReceiptOf(event)
      return receipt === null
        ? null
        : { id: String(receipt.seq).padStart(FOLD_RECEIPT_ID_WIDTH, '0'), role: 'start' }
    }

    const foldReceiptDefinition = {
      kind: FOLD_RECEIPT_KIND,
      target: 'chat',
      match: matchFoldReceipt,
      start(_context, match, reader) {
        return foldReceiptOf(match.event, reader)
      },
      update(context) {
        return context.state
      },
      buildViewNode(context) {
        const receipt = context.state
        if (receipt === null || receipt === undefined) return null
        return {
          key: context.key,
          kind: FOLD_RECEIPT_KIND,
          id: context.id,
          target: 'chat',
          anchorSeq: receipt.anchorSeq,
          // A delayed replacement is appended in a later turn's execution
          // context even though it summarizes an earlier turn. Session scope
          // avoids registering that receipt as a member/navigation anchor of
          // the commit turn; ordering comes solely from the covered turn.
          location: { kind: 'session' },
          visibility: 'visible',
          // A fold receipt is outside the turn's collapsible process run.
          groupTree: 'turn',
          data: receipt,
        }
      },
    }

    /** Always-visible chat receipt; no controls, data fetching, or session writes. */
    function FoldReceiptView(props) {
      const receipt = props && props.node && props.node.data
      if (receipt === null || typeof receipt !== 'object' || typeof receipt.summary !== 'string') return null
      return h('div', {
        style: style.receipt,
        role: 'note',
        'aria-label': '上下文归档统计：' + receipt.summary,
        'data-ctxlod-receipt': String(receipt.id),
        'data-ctxlod-level': String(receipt.level),
      },
      h('div', { style: style.receiptHead },
        h('strong', { style: style.receiptTitle }, 'LOD ' + String(receipt.level) + ' 上下文归档'),
        h('span', { style: style.receiptScope }, '仅界面提示 · 不进入模型上下文')),
      h('div', { style: style.receiptBody }, receipt.summary))
    }

    return {
      inject: ['slots', 'uiConversation'],
      apply(ctx) {
        const readConfigForms = (scope) => {
          try {
            if (scope && typeof scope.get === 'function') return scope.get('configForms') || null
            if (scope && scope.configForms) return scope.configForms
          } catch { /* optional service unavailable */ }
          return null
        }
        setForms(readConfigForms(ctx))
        ctx.effect(() => () => setForms(null), 'ctxlod: configForms')
        // Optional-service lifecycle: do not assume configForms was ready at
        // apply. Cordis calls this again when it appears and runs the child
        // cleanup when it goes away; no getSnapshot side effect is involved.
        if (typeof ctx.inject === 'function') {
          ctx.inject(['configForms'], (configCtx) => {
            setForms(readConfigForms(configCtx))
            if (configCtx && typeof configCtx.effect === 'function') {
              configCtx.effect(() => () => setForms(null), 'ctxlod: configForms binding')
            }
          })
        }
        ctx.slots.inject('plugins.bundle.config', () =>
          ctx.slots.register({ name: 'plugins.bundle.config', key: 'dsh-ctx-lod' }, BundleConfig))

        ctx.effect(() => {
          const disposeReceipts = ctx.uiConversation.events.register(foldReceiptDefinition)
          const disposeTurnIndex = ctx.uiConversation.events.register(foldTurnIndexDefinition)
          return () => {
            if (typeof disposeReceipts === 'function') disposeReceipts()
            if (typeof disposeTurnIndex === 'function') disposeTurnIndex()
          }
        }, 'ctxlod: fold receipts')
        ctx.slots.inject('conversation.chat.node', () =>
          ctx.slots.register({ name: 'conversation.chat.node', key: FOLD_RECEIPT_KIND }, FoldReceiptView))

        // DSH 0.3.0-rc.4 public slot: a custom Session-panel section sits
        // beside the built-in Environment section. The context meter lives
        // only here; the composer dock is deliberately left to the host's
        // built-in activity/usage pills. Older hosts never declare this slot,
        // leaving the existing configuration/receipts intact.
        ctx.slots.inject('conversation.session.panel.section', () =>
          ctx.slots.register({
            name: 'conversation.session.panel.section',
            id: 'ctxlod-context',
            order: 10,
            label: 'LOD 上下文',
          }, LodPanelSection))
      },
    }
  },
})
