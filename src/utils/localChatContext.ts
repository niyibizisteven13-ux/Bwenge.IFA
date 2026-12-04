export type LocalTurn = {role:"user"|"assistant";content:string};

// The browser owns conversation history. Never accept a system role from the client.
export function recentLocalTurns(value:unknown): LocalTurn[] {
  if (!Array.isArray(value)) return [];
  const pairs: LocalTurn[] = [];
  let bytes = 0;
  const items = value.slice(-20);
  for (let i = items.length - 2; i >= 0; i -= 2) {
    const user = items[i], assistant = items[i+1];
    if (user?.role !== "user" || assistant?.role !== "assistant" ||
        typeof user.content !== "string" || typeof assistant.content !== "string") break;
    const cost = Buffer.byteLength(user.content) + Buffer.byteLength(assistant.content);
    if (cost + bytes > 2000) break;
    bytes += cost;
    pairs.unshift({role:"user",content:user.content},{role:"assistant",content:assistant.content});
  }
  return pairs;
}
