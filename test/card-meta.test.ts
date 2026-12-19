import { describe, expect, it } from 'vitest'
import { commitHigherLodFold, commitLod1Fold } from '../src/host/commit.js'
import { renderLod2Artifact } from '../src/core/lod2.js'
import {
  archiveFilePriority,
  buildMediaRegistry,
  isTemporaryArchiveFilePath,
  nextCardId,
  normalizeArchiveFilePath,
  normalizeFileRefs,
} from '../src/core/card-meta.js'
import {
  appendAssistantMessage, appendUserMessage, createRealSession, imageBlock, restoreRealSession, textBlock,
} from './fixtures.js'

function appendTurnWithImage(session: any, label: string, imageId: string): void {
  appendUserMessage(session, [textBlock('request ' + label + ' exact identifier deepseek-v4.1-flash. ' + 'detail '.repeat(180)), imageBlock(imageId, imageId + '.png')])
  appendAssistantMessage(session, 'reply ' + label + ' threshold 0.85. ' + 'done '.repeat(30))
}

describe('short card id and media id persistence', () => {
  it('allocates ids from committed surface replacements, never background sidecar reservations', () => {
    const events: any[] = [
      { seq: 0, time: 0, type: 'plugin:ctxlod/artifact', ignorable: true, data: { cardId: 'L2-4' } },
      { seq: 1, time: 0, type: 'plugin:ctxlod/lod1-brick', ignorable: true, data: { cardId: 'L1-7' } },
      { seq: 2, time: 0, type: 'plugin:ctxlod/turn-segment', ignorable: true, data: { cardId: 'L1-2' } },
    ]
    expect(nextCardId(events, 1)).toBe('L1-1')
    expect(nextCardId(events, 2)).toBe('L2-1')
    expect(nextCardId(events, 3)).toBe('L3-1')
  })

  it('assigns M-n by first raw appearance, dedupes attachments, and keeps ids stable after restore and fork', async () => {
    const firstEvents = [
      { seq: 0, time: 0, type: 'user/message', data: { content: [imageBlock('a'), imageBlock('b')] } },
      { seq: 1, time: 0, type: 'user/message', data: { content: [imageBlock('b'), imageBlock('c')] } },
    ]
    const registry = buildMediaRegistry(firstEvents as any)
    expect(registry.refs).toEqual([
      { mediaId: 'M-1', seq: 0, attachmentId: 'sha256:a', mime: 'image/png' },
      { mediaId: 'M-2', seq: 0, attachmentId: 'sha256:b', mime: 'image/png' },
      { mediaId: 'M-3', seq: 1, attachmentId: 'sha256:c', mime: 'image/png' },
    ])

    const { session } = createRealSession('ids-original')
    appendTurnWithImage(session, 'one', 'a')
    const first = await commitLod1Fold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg' })
    expect(first.source.cardId).toBe('L1-1')
    expect(first.source.mediaRefs).toEqual([{ mediaId: 'M-1', seq: Number(first.source.coveredMinSeq), attachmentId: 'sha256:a', mime: 'image/png' }])
    expect(first.text).toContain('（附图片 [M-1]）')
    expect(first.text).toContain('LOD1级归档，id：L1-1')

    appendTurnWithImage(session, 'two', 'b')
    const second = await commitLod1Fold({ session, startIndex: 1, endIndex: 2, configHash: 'cfg' })
    expect(second.source.cardId).toBe('L1-2')
    expect(second.source.mediaRefs).toEqual([{ mediaId: 'M-2', seq: Number(second.source.coveredMinSeq), attachmentId: 'sha256:b', mime: 'image/png' }])
    expect(second.text).toContain('（附图片 [M-2]）')

    const parents = [first, second].map(fold => ({
      seq: Number(fold.seq), level: 1, cardId: fold.source.cardId as string, text: fold.text,
      sourceSpans: fold.source.sourceSpans, rawTokens: fold.source.rawTokens,
      mediaRefs: fold.source.mediaRefs, skills: fold.source.skills, files: fold.source.files,
    }))
    const parsedSummary = { directives: [{ rule: 'Keep exact identifier deepseek-v4.1-flash.' }], summary: '### 阶段总览与用户诉求\nTwo turns were archived.' }
    const l2 = renderLod2Artifact({ level: 2, parents, parsed: parsedSummary, cardId: 'L2-1' })
    expect(l2.artifact.text).toContain('下级LOD1范围：L1-1 - L1-2')
    expect(l2.artifact.mediaRefs?.map(ref => ref.mediaId)).toEqual(['M-1', 'M-2'])
    const promoted = await commitHigherLodFold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg', artifact: l2.artifact })
    expect(promoted.source.cardId).toBe('L2-1')
    expect(promoted.source.level).toBe(2)
    expect(promoted.source.childCardIds).toEqual(['L1-1', 'L1-2'])
    expect(promoted.source.descendantRanges).toEqual([{ level: 1, firstId: 'L1-1', lastId: 'L1-2' }])
    expect(promoted.source.mediaRefs).toEqual(l2.artifact.mediaRefs)
    expect(promoted.source.directives).toEqual(parsedSummary.directives)
    expect(promoted.source.summary).toMatch(/^L2-1 · 覆盖 /)
    expect(promoted.source.modelSummary).toBe(parsedSummary.summary)

    appendTurnWithImage(session, 'three', 'c')
    const third = await commitLod1Fold({ session, startIndex: 1, endIndex: 2, configHash: 'cfg' })
    expect(third.source.cardId).toBe('L1-3')
    expect(third.source.mediaRefs?.[0]?.mediaId).toBe('M-3')
    expect(third.text).toContain('（附图片 [M-3]）')

    // Restart from the complete append-only log: ids continue monotonically.
    const eventsAtRestart = await session.readEvents()
    const restored = restoreRealSession('ids-restart', eventsAtRestart)
    expect(nextCardId(eventsAtRestart, 1)).toBe('L1-4')
    expect(nextCardId(eventsAtRestart, 2)).toBe('L2-2')
    const l2Raw = (await restored.session.readEvents()).find((event: any) => event.data?.source?.cardId === 'L2-1') as any
    expect(l2Raw.data.source).toMatchObject({
      cardId: 'L2-1', level: 2, childCardIds: ['L1-1', 'L1-2'], directives: parsedSummary.directives,
      summary: expect.stringMatching(/^L2-1 · 覆盖 /), modelSummary: parsedSummary.summary,
    })
    appendTurnWithImage(restored.session, 'four', 'd')
    const fourthStart = restored.session.surface.nodes.length - 2
    const fourth = await commitLod1Fold({ session: restored.session, startIndex: fourthStart, endIndex: fourthStart + 1, configHash: 'cfg' })
    expect(fourth.source.cardId).toBe('L1-4')
    expect(fourth.source.mediaRefs?.[0]?.mediaId).toBe('M-4')
    expect(fourth.text).toContain('（附图片 [M-4]）')

    // Fork inherits the same prefix and continues with the next free L1 id and M id.
    const forkEvents = await restored.session.readEvents()
    const fork = restoreRealSession('ids-fork', forkEvents, true)
    expect(nextCardId(forkEvents, 1)).toBe('L1-5')
    appendTurnWithImage(fork.session, 'five', 'e')
    const fifthStart = fork.session.surface.nodes.length - 2
    const fifth = await commitLod1Fold({ session: fork.session, startIndex: fifthStart, endIndex: fifthStart + 1, configHash: 'cfg' })
    expect(fifth.source.cardId).toBe('L1-5')
    expect(fifth.source.mediaRefs?.[0]?.mediaId).toBe('M-5')
    expect(fifth.text).toContain('（附图片 [M-5]）')
    // The original branch stays untouched by fork-only events.
    expect((await restored.session.readEvents()).some((event: any) => event.data?.source?.cardId === 'L1-5')).toBe(false)
  })
})

describe('archive file reference canonicalization', () => {
  it('normalizes separators and cwd-relative paths without stripping sibling prefixes', () => {
    const scope = { cwd: 'D:\\Development\\AI\\dsh-ctx-lod' }
    expect(normalizeArchiveFilePath('D:\\Development\\AI\\dsh-ctx-lod\\src\\core\\lod2.ts', scope))
      .toBe('src/core/lod2.ts')
    expect(normalizeArchiveFilePath('d:/development/ai/dsh-ctx-lod\\src/./host/..\\host\\baker.ts', scope))
      .toBe('src/host/baker.ts')
    expect(normalizeArchiveFilePath('./src\\card-meta.ts', scope)).toBe('src/card-meta.ts')
    expect(normalizeArchiveFilePath('D:\\Development\\AI\\dsh-ctx-lod-other\\src\\x.ts', scope))
      .toBe('D:/Development/AI/dsh-ctx-lod-other/src/x.ts')
    expect(normalizeArchiveFilePath('D:\\Development\\AI\\dsh-ctx-lod', scope)).toBeUndefined()
    expect(normalizeArchiveFilePath('"D:\\Development\\AI\\dsh-ctx-lod\\README.md"', scope)).toBe('README.md')
  })

  it('preserves UNC roots and strips drive-root scopes without losing a character', () => {
    expect(normalizeArchiveFilePath('\\\\server\\share\\dir\\file.ts', { cwd: 'C:\\repo' }))
      .toBe('//server/share/dir/file.ts')
    expect(normalizeArchiveFilePath('\\\\Server\\Share\\Repo\\src\\a.ts', { cwd: '\\\\server\\share\\repo' }))
      .toBe('src/a.ts')
    expect(normalizeArchiveFilePath('C:\\src\\a.ts', { cwd: 'C:\\' })).toBe('src/a.ts')
    expect(normalizeArchiveFilePath('C:\\src\\a.ts', { cwd: 'C:/' })).toBe('src/a.ts')
  })

  it('deduplicates Windows drive and UNC paths case-insensitively by source order', () => {
    expect(normalizeFileRefs([
      { seq: 1, path: 'C:\\Repo\\Src\\Alpha.ts' },
      { seq: 2, path: 'c:\\repo\\src\\alpha.ts' },
    ], { cwd: 'C:\\Repo' })).toEqual([{ seq: 1, path: 'Src/Alpha.ts' }])
    expect(normalizeFileRefs([
      { seq: 3, path: '\\\\Server\\Share\\Src\\Alpha.ts' },
      { seq: 4, path: '//server/share/src/alpha.ts' },
    ])).toEqual([{ seq: 3, path: '//Server/Share/Src/Alpha.ts' }])
  })

  it('filters temporary names, backups and OS temp directories before dedupe and source-first sorting', () => {
    const scope = { cwd: 'D:\\Development\\AI\\dsh-ctx-lod' }
    expect(isTemporaryArchiveFilePath('src/tmp-debug.ts')).toBe(true)
    expect(isTemporaryArchiveFilePath('temp-script.ts')).toBe(true)
    expect(isTemporaryArchiveFilePath('src/cache.tmp')).toBe(true)
    expect(isTemporaryArchiveFilePath('src/cache.bak')).toBe(true)
    expect(isTemporaryArchiveFilePath('C:/Users/someone/AppData/Local/Temp/x.ts')).toBe(true)
    expect(isTemporaryArchiveFilePath('/tmp/x.ts')).toBe(true)
    expect(isTemporaryArchiveFilePath('src/core/lod2.ts')).toBe(false)
    expect(archiveFilePriority('src/core/lod2.ts')).toBeLessThan(archiveFilePriority('README.md'))
    expect(archiveFilePriority('README.md')).toBeLessThan(archiveFilePriority('test/lod2.test.ts'))
    expect(archiveFilePriority('test/lod2.test.ts')).toBeLessThan(archiveFilePriority('experiments/a.ts'))
    const files = normalizeFileRefs([
      { seq: 20, path: 'src\\b.ts' },
      { seq: 10, path: 'src/a.ts' },
      { seq: 11, path: 'src/a.ts' },
      { seq: 4, path: 'src/a.ts' },
      { seq: 5, path: 'README.md' },
      { seq: 30, path: 'test/a.test.ts' },
      { seq: 1, path: 'src/tmp-debug.ts' },
      { seq: 2, path: 'src/card.tmp' },
      { seq: 3, path: 'src/card.bak' },
      { seq: 6, path: 'C:\\Users\\someone\\AppData\\Local\\Temp\\x.ts' },
      { seq: 7, path: '/tmp/x.ts' },
      { seq: 8, path: '%TEMP%/x.ts' },
      { seq: 9, path: 'scratch/tmp-helper.ts' },
      { seq: 12, path: 'experiments/a.ts' },
    ], scope)
    expect(files).toEqual([
      { seq: 4, path: 'src/a.ts' },
      { seq: 20, path: 'src/b.ts' },
      { seq: 5, path: 'README.md' },
      { seq: 30, path: 'test/a.test.ts' },
      { seq: 12, path: 'experiments/a.ts' },
    ])
    expect(normalizeFileRefs([{ seq: 1, path: 'D:\\Development\\AI\\dsh-ctx-lod\\src\\core\\lod2.ts' }], scope))
      .toEqual([{ seq: 1, path: 'src/core/lod2.ts' }])
  })
})
