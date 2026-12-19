/*
 * Client contributions for dsh-ctx-lod: its visual configuration page, the
 * user-visible receipt for every formal context fold, and the read-only LOD
 * accounting shown in the composer dock and the right-hand Session panel.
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
    let resolveFormsImpl = () => null
    const listeners = new Set()
    const setForms = (value) => {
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
      receiptMark: {
        fontSize: '10px', fontWeight: 700, letterSpacing: '0.06em',
        color: 'var(--dsw-alias-brand-primary)',
      },
      receiptTitle: { fontSize: '12px', fontWeight: 600 },
      receiptScope: {
        marginLeft: 'auto', fontSize: '11px', color: 'var(--dsw-alias-label-secondary)',
      },
      receiptBody: { fontSize: '13px', fontVariantNumeric: 'tabular-nums' },
      dockAnchor: { position: 'relative', display: 'inline-flex', minWidth: 0 },
      dockPill: {
        display: 'inline-flex', alignItems: 'center', gap: '6px', minWidth: 0, maxWidth: '100%',
        padding: '4px 9px', border: '1px solid var(--dsw-alias-border-l1)', borderRadius: '999px',
        background: 'var(--dsw-alias-bg-layer-1)', color: 'var(--dsw-alias-label-secondary)',
        fontSize: '12px', lineHeight: '18px', fontVariantNumeric: 'tabular-nums',
        whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', cursor: 'pointer',
      },
      dockDot: {
        width: '7px', height: '7px', borderRadius: '50%', flex: 'none',
        background: 'var(--dsw-alias-brand-primary)',
      },
      dockStrong: { color: 'var(--dsw-alias-label-primary)', fontWeight: 600 },
      dockDim: { color: 'var(--dsw-alias-label-tertiary)' },
      lodDialog: {
        position: 'fixed', right: '24px', bottom: '108px', zIndex: 1000,
        width: 'min(420px, calc(100vw - 32px))', maxHeight: 'min(72vh, 580px)', overflowY: 'auto',
        boxSizing: 'border-box', padding: '16px', borderRadius: '12px',
        border: '1px solid var(--dsw-alias-border-l1)', background: 'var(--dsw-alias-bg-layer-1)',
        color: 'var(--dsw-alias-label-primary)',
        boxShadow: 'var(--dsw-elevation-panel, 0 10px 30px rgba(0, 0, 0, 0.28))',
      },
      lodDialogHead: { display: 'flex', alignItems: 'baseline', gap: '8px', marginBottom: '10px' },
      lodDialogTitle: { fontSize: '14px', fontWeight: 650 },
      lodDialogHint: { marginLeft: 'auto', fontSize: '11px', color: 'var(--dsw-alias-label-tertiary)' },
      lodPanel: { display: 'flex', flexDirection: 'column', gap: '6px', padding: '2px 6px 6px' },
      lodBody: { display: 'flex', flexDirection: 'column', gap: '8px', minWidth: 0 },
      lodTotalRow: { display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', gap: '5px', minWidth: 0 },
      lodTotalValue: { fontSize: '15px', fontWeight: 700, fontVariantNumeric: 'tabular-nums' },
      lodTotalSuffix: { fontSize: '11px', color: 'var(--dsw-alias-label-tertiary)' },
      lodPercent: {
        marginLeft: 'auto', fontSize: '13px', fontWeight: 650,
        color: 'var(--dsw-alias-brand-primary)', fontVariantNumeric: 'tabular-nums',
      },
      lodMeter: {
        display: 'flex', width: '100%', height: '7px', gap: '1px', overflow: 'hidden',
        borderRadius: '999px', background: 'var(--dsw-alias-interactive-bg-hover)',
      },
      lodSegment: { height: '100%', minWidth: '2px' },
      lodSaved: {
        display: 'flex', flexWrap: 'wrap', alignItems: 'baseline', gap: '2px 10px',
        padding: '7px 9px', borderRadius: '8px', background: 'var(--dsw-alias-interactive-bg-hover)',
        fontSize: '12px', lineHeight: 1.5, color: 'var(--dsw-alias-label-secondary)',
      },
      lodSavedStrong: { color: 'var(--dsw-alias-label-primary)', fontWeight: 650, fontVariantNumeric: 'tabular-nums' },
      lodRows: { display: 'flex', flexDirection: 'column', gap: '5px', minWidth: 0 },
      lodRow: {
        display: 'flex', alignItems: 'center', gap: '6px', minWidth: 0,
        padding: '4px 5px', borderRadius: '6px', fontSize: '12px', lineHeight: '18px',
      },
      lodSwatch: { width: '8px', height: '8px', borderRadius: '3px', flex: 'none' },
      lodLayerName: { width: '42px', flex: 'none', fontWeight: 650, whiteSpace: 'nowrap' },
      lodLayerMeta: {
        flex: '1 1 0', minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
        fontSize: '11px', color: 'var(--dsw-alias-label-tertiary)',
      },
      lodLayerTokens: {
        flex: 'none', fontWeight: 650, fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap',
      },
      lodLayerPercent: {
        width: '42px', flex: 'none', textAlign: 'right', fontSize: '11px',
        color: 'var(--dsw-alias-label-tertiary)', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap',
      },
      lodCards: { display: 'flex', flexWrap: 'wrap', gap: '4px', padding: '0 5px 3px 25px' },
      lodCardChip: {
        padding: '1px 5px', borderRadius: '5px', fontSize: '11px', lineHeight: '17px',
        color: 'var(--dsw-alias-label-secondary)', background: 'var(--dsw-alias-interactive-bg-hover)',
        fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap',
      },
      lodFixed: {
        display: 'flex', flexDirection: 'column', gap: '2px', paddingTop: '6px',
        borderTop: '1px solid var(--dsw-alias-border-l1)',
      },
      lodFoot: { fontSize: '10px', lineHeight: 1.55, color: 'var(--dsw-alias-label-tertiary)' },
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
            setStatus({ ok: true, text: '已保存；配置将在插件重新加载后生效' })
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
      // The config service may arrive after apply(); retry on first read so a
      // late service still populates the page when the slot renders.
      const service = React.useSyncExternalStore(subscribeForms, () => {
        if (forms === null) forms = resolveFormsImpl()
        return forms
      })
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
      'var(--dsw-alias-brand-primary)',
      '#8b78ff',
      '#e5a23c',
      '#2fa88c',
      '#d168a4',
      '#4d9de0',
    ]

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
      if (tokens >= 1000000) return compactNumber(tokens / 1000000, 2) + 'M'
      if (tokens >= 1000) return compactNumber(tokens / 1000, 1) + 'K'
      return String(Math.round(tokens))
    }

    function formatSavedPercent(value) {
      const bounded = Math.max(0, Math.min(100, finiteNumber(value, 0)))
      return compactNumber(bounded, 1) + '%'
    }

    function occupancyPercent(tokens, contextWindow) {
      if (!(contextWindow > 0)) return undefined
      const percent = Math.max(0, tokens / contextWindow * 100)
      return compactNumber(percent, percent >= 10 ? 0 : 1) + '%'
    }

    function layerColor(level) {
      if (level === 0) return 'var(--dsw-alias-label-tertiary)'
      return LAYER_COLORS[(Math.abs(Math.round(level)) - 1) % LAYER_COLORS.length]
    }

    function normalizeLedger(raw) {
      if (raw === null || typeof raw !== 'object' || raw.version !== 1 || !Array.isArray(raw.layers)) return null
      const totalTokens = finiteNumber(raw.totalTokens, -1)
      if (totalTokens < 0) return null
      const contextWindow = finiteNumber(raw.contextWindow, 0) > 0 ? finiteNumber(raw.contextWindow, 0) : undefined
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
        layers,
        archivedRawTokens: Math.max(0, finiteNumber(raw.archivedRawTokens, 0)),
        surfaceCardTokens: Math.max(0, finiteNumber(raw.surfaceCardTokens, 0)),
        savedTokens: Math.max(0, finiteNumber(raw.savedTokens, 0)),
        savedPercent: Math.max(0, Math.min(100, finiteNumber(raw.savedPercent, 0))),
      }
    }

    function layerDescription(layer) {
      if (layer.level === 0) return layer.count + ' 项未折叠原文'
      const formal = Math.max(0, layer.count - layer.interimCount)
      if (layer.interimCount > 0) return formal + ' 张正式 · ' + layer.interimCount + ' 张阶段'
      return layer.count + ' 张归档卡'
    }

    function ledgerSegments(ledger) {
      const segments = []
      for (const layer of ledger.layers) {
        if (layer.tokens > 0) {
          segments.push({
            key: 'lod-' + layer.level,
            label: layer.level === 0 ? 'LOD0 原文' : 'LOD' + layer.level,
            tokens: layer.tokens,
            color: layerColor(layer.level),
          })
        }
      }
      if (ledger.systemTokens > 0) {
        segments.push({ key: 'system', label: '系统提示', tokens: ledger.systemTokens, color: 'var(--dsw-alias-label-tertiary)' })
      }
      if (ledger.toolsTokens > 0) {
        segments.push({ key: 'tools', label: '工具定义', tokens: ledger.toolsTokens, color: '#b58b51' })
      }
      if (ledger.developerTokens > 0) {
        segments.push({ key: 'developer', label: 'Developer 指令', tokens: ledger.developerTokens, color: '#4f9c84' })
      }
      return segments
    }

    function LodLedgerBody(props) {
      const ledger = normalizeLedger(props && props.ledger)
      if (ledger === null) return null
      const segments = ledgerSegments(ledger)
      const segmentTotal = segments.reduce((sum, segment) => sum + segment.tokens, 0)
      const occupancy = occupancyPercent(ledger.totalTokens, ledger.contextWindow)
      const segmentLabel = segments
        .map(segment => segment.label + ' 约 ' + formatTokens(segment.tokens) + ' tokens')
        .join('，')
      const fixedRows = [
        { key: 'system', label: '系统提示', tokens: ledger.systemTokens, color: 'var(--dsw-alias-label-tertiary)' },
        { key: 'tools', label: '工具定义', tokens: ledger.toolsTokens, color: '#b58b51' },
        { key: 'developer', label: 'Developer 指令', tokens: ledger.developerTokens, color: '#4f9c84' },
      ].filter(row => row.tokens > 0)

      return h('div', { style: style.lodBody, 'data-ctxlod-ledger': '' },
        h('div', { style: style.lodTotalRow },
          h('strong', { style: style.lodTotalValue }, formatTokens(ledger.totalTokens) + ' tokens'),
          h('span', { style: style.lodTotalSuffix },
            ledger.contextWindow === undefined ? ' · 窗口未知' : ' / ' + formatTokens(ledger.contextWindow)),
          h('span', { style: style.lodPercent }, occupancy === undefined ? '—' : occupancy)),
        h('div', {
          style: style.lodMeter,
          role: 'img',
          'aria-label': segments.length === 0 ? '当前上下文占用为零' : '上下文占用构成：' + segmentLabel,
        }, segments.map(segment => h('div', {
          key: segment.key,
          title: segment.label + ' 约 ' + formatTokens(segment.tokens) + ' tokens',
          style: {
            ...style.lodSegment,
            width: (segmentTotal > 0 ? segment.tokens / segmentTotal * 100 : 0) + '%',
            background: segment.color,
          },
        }))),
        h('div', { style: style.lodSaved },
          h('span', { style: style.lodSavedStrong }, '节省 ' + formatTokens(ledger.savedTokens) + ' tokens'),
          h('span', { style: style.lodSavedStrong }, '等效成本估算 ↓ ' + formatSavedPercent(ledger.savedPercent)),
          h('span', null,
            '已折叠原始 ' + formatTokens(ledger.archivedRawTokens)
            + ' → 在屏卡片 ' + formatTokens(ledger.surfaceCardTokens))),
        h('div', { style: style.lodRows, 'data-ctxlod-layers': '' },
          ledger.layers.map(layer => {
            const visibleCards = layer.cards.slice(0, 12)
            const remaining = layer.cards.length - visibleCards.length
            return h('div', { key: 'layer-' + layer.level, 'data-ctxlod-layer': String(layer.level) },
              h('div', { style: style.lodRow },
                h('span', { style: { ...style.lodSwatch, background: layerColor(layer.level) } }),
                h('span', { style: style.lodLayerName }, 'LOD' + String(layer.level)),
                h('span', { style: style.lodLayerMeta }, layerDescription(layer)),
                h('span', { style: style.lodLayerTokens }, formatTokens(layer.tokens) + ' tok'),
                h('span', { style: style.lodLayerPercent },
                  occupancyPercent(layer.tokens, ledger.contextWindow) || '—')),
              visibleCards.length === 0 ? null : h('div', { style: style.lodCards },
                visibleCards.map(card => h('span', {
                  key: card.id + '-' + String(card.seq),
                  style: style.lodCardChip,
                  title: card.id + ' · 约 ' + formatTokens(card.tokens) + ' tokens'
                    + (card.rawTokens > 0 ? ' · 原始 ' + formatTokens(card.rawTokens) : '')
                    + (card.interim === true ? ' · 轮内阶段卡' : ''),
                }, card.id + ' · ' + formatTokens(card.tokens) + (card.interim === true ? ' 阶段' : ''))),
                remaining > 0 ? h('span', { style: style.lodCardChip }, '+' + String(remaining) + ' 张') : null),
            )
          })),
        fixedRows.length === 0 ? null : h('div', { style: style.lodFixed, 'data-ctxlod-fixed': '' },
          fixedRows.map(row => {
            const percent = occupancyPercent(row.tokens, ledger.contextWindow) || '—'
            return h('div', { key: row.key, style: style.lodRow, 'data-ctxlod-fixed-row': row.key },
              h('span', { style: { ...style.lodSwatch, background: row.color } }),
              h('span', { style: style.lodLayerName }, row.label),
              h('span', { style: style.lodLayerMeta }, '原生固定开销'),
              h('span', { style: style.lodLayerTokens }, formatTokens(row.tokens) + ' tok'),
              h('span', { style: style.lodLayerPercent }, percent))
          })))
    }

    /** Right-hand Session panel section, alongside DSH's built-in Environment section. */
    function LodPanelSection(props) {
      const raw = typeof props.useProjection === 'function'
        ? props.useProjection(LEDGER_PROJECTION_KEY)
        : undefined
      const ledger = normalizeLedger(raw)
      if (ledger === null) return null
      return h('div', { style: style.lodPanel, 'data-ctxlod-panel': '' },
        h(LodLedgerBody, { ledger }),
        h('div', { style: style.lodFoot },
          '只读估算 · 仅当前在屏上下文；等效成本只按已折叠内容 token 比例折算，不含缓存折扣与模型单价。'))
    }

    /** Fourth composer-dock stat; opens a portaled detail dialog without logging anything. */
    function LodDockPill(props) {
      const raw = typeof props.useProjection === 'function'
        ? props.useProjection(LEDGER_PROJECTION_KEY)
        : undefined
      const ledger = normalizeLedger(raw)
      const [open, setOpen] = React.useState(false)
      const rootRef = typeof React.useRef === 'function' ? React.useRef(null) : { current: null }
      const panelRef = typeof React.useRef === 'function' ? React.useRef(null) : { current: null }
      if (typeof React.useEffect === 'function') {
        React.useEffect(() => {
          if (!open || typeof document === 'undefined') return undefined
          const onPointerDown = event => {
            const target = event && event.target
            if (rootRef.current && target && rootRef.current.contains(target)) return
            if (panelRef.current && target && panelRef.current.contains(target)) return
            setOpen(false)
          }
          const onKeyDown = event => {
            if (event && event.key === 'Escape') setOpen(false)
          }
          document.addEventListener('pointerdown', onPointerDown)
          document.addEventListener('keydown', onKeyDown)
          return () => {
            document.removeEventListener('pointerdown', onPointerDown)
            document.removeEventListener('keydown', onKeyDown)
          }
        }, [open])
      }
      const Portal = typeof props.useDocumentPortal === 'function' ? props.useDocumentPortal() : null
      if (ledger === null) return null
      const savingsText = formatTokens(ledger.savedTokens) + ' tokens'
      const costText = formatSavedPercent(ledger.savedPercent)
      const reading = 'LOD 累计节省约 ' + savingsText + '，等效输入成本估算降低 ' + costText
      const panel = open ? h('div', {
        ref: panelRef,
        style: style.lodDialog,
        role: 'dialog',
        'aria-label': 'LOD 上下文分层统计',
        'data-ctxlod-dialog': '',
      },
      h('div', { style: style.lodDialogHead },
        h('strong', { style: style.lodDialogTitle }, 'LOD 上下文分层'),
        h('span', { style: style.lodDialogHint }, '仅当前在屏 · 只读估算')),
      h(LodLedgerBody, { ledger }),
      h('div', { style: style.lodFoot },
        '节省量只统计当前在屏的正式归档卡与阶段卡，不包含后台预烤或已下屏的历史卡。'
        + '等效成本按已折叠内容的 token 节省比例估算，不代表账单金额，也不含缓存折扣与模型单价。')) : null
      return h('span', {
        ref: rootRef,
        style: style.dockAnchor,
        'data-ctxlod-dock': '',
      },
      h('button', {
        type: 'button',
        style: style.dockPill,
        'aria-haspopup': 'dialog',
        'aria-expanded': open,
        'aria-label': reading,
        title: reading + ' · 点击查看分层明细',
        onClick: () => setOpen(!open),
      },
      h('span', { style: style.dockDot }),
      h('span', null,
        'LOD 省 ',
        h('span', { style: style.dockStrong }, formatTokens(ledger.savedTokens)),
        ' tok'),
      h('span', { style: style.dockDim }, '·'),
      h('span', null,
        '成本估算↓ ',
        h('span', { style: style.dockStrong }, costText))),
      open ? (Portal ? h(Portal, null, panel) : panel) : null)
    }

    const FOLD_RECEIPT_KIND = 'ctxlod-fold-receipt'
    const LOD_SOURCE_KIND = /^ctxlod-lod([1-9]\d*)$/

    /*
     * Read only the durable receipt already attached to a formal replacement.
     * Sidecar bricks, prebake tasks, appended messages and unrelated notices
     * deliberately do not match.
     */
    function foldReceiptOf(event) {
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
        ? id + ' · 上下文已折叠'
        : raw.length > 320 ? raw.slice(0, 319) + '…' : raw
      const seq = Number(event.seq)
      if (!Number.isSafeInteger(seq) || seq < 0) return null
      // A delayed fold can be committed after a later turn already finalized
      // (for example L1-16 before L1-15). Anchor the user-visible receipt at
      // the covered range's end, not at commit time, so receipts stay in
      // archive order and remain beside the content they summarize.
      let anchorSeq = seq
      let hasAnchor = false
      const coveredMaxSeq = Number(source.coveredMaxSeq)
      if (Number.isSafeInteger(coveredMaxSeq) && coveredMaxSeq >= 0 && coveredMaxSeq <= seq) {
        anchorSeq = coveredMaxSeq
        hasAnchor = true
      }
      if (Array.isArray(source.sourceSpans)) {
        for (const span of source.sourceSpans) {
          if (!Array.isArray(span)) continue
          const coveredEnd = Number(span[1])
          if (Number.isSafeInteger(coveredEnd) && coveredEnd >= 0 && coveredEnd <= seq) {
            anchorSeq = hasAnchor ? Math.max(anchorSeq, coveredEnd) : coveredEnd
            hasAnchor = true
          }
        }
      }
      return { id, level, summary, seq, anchorSeq }
    }

    function matchFoldReceipt(event) {
      const receipt = foldReceiptOf(event)
      return receipt === null ? null : { id: String(receipt.seq), role: 'start' }
    }

    const foldReceiptDefinition = {
      kind: FOLD_RECEIPT_KIND,
      target: 'chat',
      match: matchFoldReceipt,
      start(_context, match) {
        return foldReceiptOf(match.event)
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
          location: context.start ? context.start.location : { kind: 'unresolved' },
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
        'aria-label': '上下文折叠统计：' + receipt.summary,
        'data-ctxlod-receipt': String(receipt.id),
        'data-ctxlod-level': String(receipt.level),
      },
      h('div', { style: style.receiptHead },
        h('span', { style: style.receiptMark }, 'LOD'),
        h('strong', { style: style.receiptTitle }, '上下文已折叠'),
        h('span', { style: style.receiptScope }, '仅界面提示 · 不进入模型上下文')),
      h('div', { style: style.receiptBody }, receipt.summary))
    }

    return {
      inject: ['slots', 'uiConversation'],
      apply(ctx) {
        const resolve = () => {
          try { return ctx.get('configForms') || null } catch { return null }
        }
        resolveFormsImpl = resolve
        setForms(resolve())
        ctx.effect(() => () => setForms(null), 'ctxlod: configForms')
        ctx.slots.inject('plugins.bundle.config', () =>
          ctx.slots.register({ name: 'plugins.bundle.config', key: 'dsh-ctx-lod' }, BundleConfig))

        ctx.effect(
          () => ctx.uiConversation.events.register(foldReceiptDefinition),
          'ctxlod: fold receipts',
        )
        ctx.slots.inject('conversation.chat.node', () =>
          ctx.slots.register({ name: 'conversation.chat.node', key: FOLD_RECEIPT_KIND }, FoldReceiptView))

        // DSH 0.3.0-rc.4 public slots: a fresh dock id appends beside the
        // built-in activity/usage pills; a custom Session-panel section sits
        // beside the built-in Environment section. Older hosts simply never
        // declare these slots, leaving the existing configuration/receipts intact.
        ctx.slots.inject('conversation.composer.dock', () =>
          ctx.slots.register({ name: 'conversation.composer.dock', id: 'ctxlod', order: 2 }, LodDockPill))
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
