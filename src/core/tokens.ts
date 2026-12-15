/**
 * Deterministic, dependency-free token estimates used by LOD1 stats now and
 * later by the Phase 3 calibrator. ASCII letters ~0.28, CJK ~0.65, symbols and
 * digits ~0.45; rounded upward to whole tokens.
 */

function isCjk(cp: number): boolean {
  return (cp >= 0x3400 && cp <= 0x4dbf)
    || (cp >= 0x4e00 && cp <= 0x9fff)
    || (cp >= 0xf900 && cp <= 0xfaff)
    || (cp >= 0x20000 && cp <= 0x2fa1f)
    || (cp >= 0x3040 && cp <= 0x30ff)
    || (cp >= 0xac00 && cp <= 0xd7af)
}

function isAsciiLetter(cp: number): boolean {
  return (cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)
}

/** Unrounded character-class weight; calibrators scale this by observed route ratio. */
export function weightedTokens(text: string): number {
  let weighted = 0
  for (const character of text) {
    const cp = character.codePointAt(0) ?? 0
    if (isCjk(cp)) weighted += 0.65
    else if (isAsciiLetter(cp)) weighted += 0.28
    else weighted += 0.45
  }
  return weighted
}

export function estimateTokens(text: string): number {
  return Math.ceil(weightedTokens(text))
}

export function formatTokenK(tokens: number): string {
  if (tokens >= 1000) return (tokens / 1000).toFixed(1) + 'k'
  return String(tokens)
}
