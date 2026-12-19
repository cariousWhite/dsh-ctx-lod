/*
 * Client contributions for dsh-ctx-lod: its visual configuration page and the
 * user-visible receipt for every formal context fold.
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
      return { id, level, summary, seq }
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
          anchorSeq: receipt.seq,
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
      },
    }
  },
})
