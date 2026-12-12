// Typed client for the OpenScan2BIM backend.

export type ProjectSummary = { id: string; title: string; updated: number };
export type ProjectInfo = {
  id: string;
  title: string;
  inputs: { name: string; kind: string }[];
  status: { stages: Record<string, { summary: string; stale?: boolean }> };
  files: Record<string, boolean>;
};
export type Health = {
  ollama: boolean;
  models: string[];
  gpu: { name: string; free_gb: number; total_gb: number } | null;
};
export type ModelOptions = { default: string; think: boolean; options: { id: string; installed: boolean }[] };

export type AgentEvent =
  | { type: "thinking"; delta: string }
  | { type: "text"; delta: string }
  | { type: "tool_call"; id: string; name: string; args: Record<string, unknown> }
  | { type: "tool_result"; id: string; name: string; content: string; error: boolean }
  | { type: "progress"; tool: string; message: string }
  | { type: "artifact"; kind: "viewer" | "image" | "report" | "download"; [k: string]: unknown }
  | { type: "approval"; action: string; message: string }
  | { type: "done"; seconds: number }
  | { type: "error"; message: string };

// Blocks rendered inside an assistant turn.
export type Block =
  | { type: "thinking"; text: string; done?: boolean }
  | { type: "text"; text: string }
  | { type: "tool"; id: string; name: string; args: Record<string, unknown>; result?: string; error?: boolean; progress?: string[] };

export type ChatMessage =
  | { role: "user"; content: string }
  | { role: "assistant"; blocks: Block[]; seconds?: number; error?: string }
  | { role: "approval"; action: string; message: string; answered?: boolean };

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health").then(json<Health>),
  models: () => fetch("/api/models").then(json<ModelOptions>),
  projects: () => fetch("/api/projects").then(json<ProjectSummary[]>),
  createProject: (title = "New project") =>
    fetch("/api/projects", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) }).then(
      json<ProjectSummary>,
    ),
  project: (id: string) => fetch(`/api/projects/${id}`).then(json<ProjectInfo>),
  rename: (id: string, title: string) =>
    fetch(`/api/projects/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) }).then(json),
  remove: (id: string) => fetch(`/api/projects/${id}`, { method: "DELETE" }).then(json),
  messages: (id: string) => fetch(`/api/projects/${id}/messages`).then(json<ChatMessage[]>),
  upload: (id: string, files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return fetch(`/api/projects/${id}/files`, { method: "POST", body: fd }).then(json<{ added: { name: string; kind: string }[] }>);
  },
  link: (id: string, path: string) =>
    fetch(`/api/projects/${id}/link`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path }) }).then(
      json<{ added: { name: string; kind: string }[] }>,
    ),
};

// POST + Server-Sent Events reader (EventSource only supports GET).
export async function streamEvents(url: string, body: unknown, onEvent: (e: AgentEvent) => void, signal?: AbortSignal) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  if (!r.ok || !r.body) throw new Error(await r.text());
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i);
      buf = buf.slice(i + 2);
      const line = chunk.split("\n").find((l) => l.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)));
    }
  }
}
