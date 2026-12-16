/**
 * Persistent text templates for prompts and frozen card formats.
 *
 * Files live in the repository-level `templates/` directory next to `dist/`.
 * They are loaded once when the plugin module is evaluated; editing a file
 * and restarting DSH applies the new text without rebuilding.
 */

import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const TEMPLATE_ROOT = fileURLToPath(new URL('../../templates/', import.meta.url))

export function templateFilePath(relativePath: string): string {
  const normalized = relativePath.replace(/\\/g, '/')
  if (normalized.length === 0 || normalized.startsWith('/') || normalized.split('/').includes('..')) {
    throw new Error('dsh-ctx-lod: invalid template path ' + JSON.stringify(relativePath))
  }
  return path.join(TEMPLATE_ROOT, ...normalized.split('/'))
}

/** Read one UTF-8 template, normalize CRLF, and drop trailing blank lines. */
export function readTemplate(relativePath: string): string {
  const file = templateFilePath(relativePath)
  let raw: string
  try {
    raw = readFileSync(file, 'utf8')
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error)
    throw new Error('dsh-ctx-lod: cannot read text template ' + relativePath + ' (' + file + '): ' + detail)
  }
  return raw.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\n+$/, '')
}

/** Single-pass {{placeholder}} rendering; values are never re-scanned as templates. */
export function renderTemplate(
  template: string,
  values: Readonly<Record<string, string | number>>,
  label = 'template',
): string {
  return template.replace(/\{\{([A-Za-z0-9_]+)\}\}/g, (_match, key: string) => {
    if (!Object.prototype.hasOwnProperty.call(values, key)) {
      throw new Error('dsh-ctx-lod: ' + label + ' is missing a value for {{' + key + '}}')
    }
    return String(values[key])
  })
}
