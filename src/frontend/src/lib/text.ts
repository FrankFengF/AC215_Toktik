// Text rules for the brief's inline fields (InlineField): one line, and a character limit.

// Line breaks and runs of spaces become one space; no spaces at the ends.
export function normalizeText(s: string): string {
  return s.replace(/\s+/g, " ").trim();
}

// The part of `insert` that still fits: `current` has `selected` characters selected, which the
// insert replaces. Line breaks in the insert become spaces (the fields are one line).
export function fitInsert(current: string, selected: number, insert: string, max: number): string {
  const room = max - (current.length - selected);
  const oneLine = insert.replace(/[\r\n]+/g, " ");
  return room > 0 ? oneLine.slice(0, room) : "";
}
