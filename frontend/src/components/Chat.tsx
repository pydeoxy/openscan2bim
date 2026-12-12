import { useEffect, useRef, useState } from "react";
import { ArrowUp, Brain, ChevronDown, FileBox, FileText, Link2, Paperclip, ScanLine, Square } from "lucide-react";
import { api, streamEvents, type AgentEvent, type Block, type ChatMessage, type ModelOptions, type ProjectInfo } from "../api";
import { MessageView } from "./Message";

const SUGGESTIONS = [
  { icon: ScanLine, text: "Turn the attached scan into an IFC model and check its accuracy." },
  { icon: FileBox, text: "Summarise the attached IFC: storeys and element counts." },
  { icon: FileText, text: "What do the attached documents say about this building?" },
];

type Props = {
  projectId: string;
  info: ProjectInfo | null;
  models: ModelOptions | null;
  onArtifact: (e: Extract<AgentEvent, { type: "artifact" }>) => void;
  onChanged: () => void;
};

function apply(msgs: ChatMessage[], ev: AgentEvent): ChatMessage[] {
  const out = [...msgs];
  let last = out[out.length - 1];
  if (!last || last.role !== "assistant") {
    if (ev.type === "approval") return [...out, { role: "approval", action: ev.action, message: ev.message }];
    last = { role: "assistant", blocks: [] };
    out.push(last);
  }
  const a = { ...last, blocks: [...last.blocks] } as Extract<ChatMessage, { role: "assistant" }>;
  out[out.length - 1] = a;
  const tail = a.blocks[a.blocks.length - 1];
  switch (ev.type) {
    case "thinking":
      if (tail?.type === "thinking") a.blocks[a.blocks.length - 1] = { ...tail, text: tail.text + ev.delta };
      else a.blocks.push({ type: "thinking", text: ev.delta });
      break;
    case "text":
      if (tail?.type === "text") a.blocks[a.blocks.length - 1] = { ...tail, text: tail.text + ev.delta };
      else a.blocks.push({ type: "text", text: ev.delta });
      break;
    case "tool_call":
      if (!a.blocks.some((b) => b.type === "tool" && b.id === ev.id))
        a.blocks.push({ type: "tool", id: ev.id, name: ev.name, args: ev.args, progress: [] });
      break;
    case "progress": {
      const i = findLastIndex(a.blocks, (b) => b.type === "tool" && b.name === ev.tool && b.result === undefined);
      if (i >= 0) {
        const b = a.blocks[i] as Extract<Block, { type: "tool" }>;
        a.blocks[i] = { ...b, progress: [...(b.progress ?? []), ev.message] };
      }
      break;
    }
    case "tool_result": {
      const i = a.blocks.findIndex((b) => b.type === "tool" && b.id === ev.id);
      if (i >= 0) a.blocks[i] = { ...(a.blocks[i] as Extract<Block, { type: "tool" }>), result: ev.content, error: ev.error };
      break;
    }
    case "approval":
      out.push({ role: "approval", action: ev.action, message: ev.message });
      break;
    case "done":
      a.seconds = ev.seconds;
      break;
    case "error":
      a.error = ev.message;
      break;
  }
  return out;
}

function findLastIndex<T>(arr: T[], f: (x: T) => boolean) {
  for (let i = arr.length - 1; i >= 0; i--) if (f(arr[i])) return i;
  return -1;
}

export default function Chat({ projectId, info, models, onArtifact, onChanged }: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [model, setModel] = useState<string>("");
  const [think, setThink] = useState(true);
  const [menu, setMenu] = useState(false);
  const [drag, setDrag] = useState(false);
  const [notice, setNotice] = useState("");
  const abort = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    if (models) {
      setModel((m) => m || models.default);
      setThink(models.think);
    }
  }, [models]);

  useEffect(() => {
    setMessages([]);
    api.messages(projectId).then(setMessages).catch(() => setMessages([]));
  }, [projectId]);

  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  async function run(url: string, body: object) {
    setBusy(true);
    stick.current = true;
    abort.current = new AbortController();
    try {
      await streamEvents(url, body, (ev) => {
        if (ev.type === "artifact") onArtifact(ev);
        setMessages((m) => apply(m, ev));
      }, abort.current.signal);
    } catch (e) {
      if ((e as Error).name !== "AbortError") setMessages((m) => apply(m, { type: "error", message: String(e) }));
    } finally {
      setBusy(false);
      abort.current = null;
      onChanged();
    }
  }

  function send(text = input) {
    const t = text.trim();
    if (!t || busy) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", content: t }, { role: "assistant", blocks: [] }]);
    run(`/api/projects/${projectId}/chat`, { message: t, model, think });
  }

  function approve(ok: boolean) {
    setMessages((m) => {
      const out = m.map((x) => (x.role === "approval" && !x.answered ? { ...x, answered: true } : x));
      return [...out, { role: "assistant", blocks: [] }];
    });
    run(`/api/projects/${projectId}/resume`, { approved: ok, model, think });
  }

  async function attach(files: File[]) {
    if (!files.length) return;
    setNotice(`Uploading ${files.map((f) => f.name).join(", ")}…`);
    try {
      const r = await api.upload(projectId, files);
      setNotice(`Attached ${r.added.map((a) => a.name).join(", ")}`);
      onChanged();
    } catch (e) {
      setNotice(`Upload failed: ${(e as Error).message}`);
    }
    setTimeout(() => setNotice(""), 4000);
  }

  async function linkPath() {
    const p = window.prompt("Path of a local file to use without copying (large scans):");
    if (!p) return;
    try {
      const r = await api.link(projectId, p);
      setNotice(`Linked ${r.added.map((a) => a.name).join(", ")}`);
      onChanged();
    } catch {
      setNotice("That path is not a supported file.");
    }
    setTimeout(() => setNotice(""), 4000);
  }

  const lastAssistant = findLastIndex(messages, (m) => m.role === "assistant");
  const installed = models?.options.filter((o) => o.installed) ?? [];

  return (
    <div
      className="relative flex h-full min-w-0 flex-1 flex-col"
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={(e) => { if (e.currentTarget === e.target) setDrag(false); }}
      onDrop={(e) => { e.preventDefault(); setDrag(false); attach([...e.dataTransfer.files]); }}
    >
      <div ref={scroller} className="flex-1 overflow-y-auto scroll-thin"
        onScroll={(e) => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80; }}>
        <div className="mx-auto max-w-3xl space-y-6 px-6 pb-10 pt-8">
          {messages.length === 0 && (
            <div className="pt-[12vh] text-center">
              <h1 className="font-serif text-4xl text-ink">What are we modelling today?</h1>
              <p className="mt-3 text-muted">Attach a point cloud (E57, LAS/LAZ, PLY, PCD), an IFC or documents. Everything runs locally.</p>
              <div className="mx-auto mt-8 grid max-w-2xl gap-2 sm:grid-cols-3">
                {SUGGESTIONS.map(({ icon: Icon, text }) => (
                  <button key={text} onClick={() => send(text)}
                    className="rounded-xl border border-line bg-white p-3 text-left text-sm text-ink transition hover:border-accent/50 hover:shadow-sm">
                    <Icon size={16} className="mb-2 text-accent" />{text}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) => (
            <MessageView key={i} msg={m} live={busy && i === lastAssistant} onApprove={busy ? undefined : approve} />
          ))}
        </div>
      </div>

      <div className="mx-auto w-full max-w-3xl px-6 pb-5">
        {info && info.inputs.length > 0 && (
          <div className="mb-2 flex flex-wrap gap-1.5">
            {info.inputs.map((i) => (
              <span key={i.name} className="flex items-center gap-1 rounded-lg border border-line bg-white px-2 py-1 text-xs text-muted">
                {i.kind === "pointcloud" ? <ScanLine size={12} /> : i.kind === "ifc" ? <FileBox size={12} /> : <FileText size={12} />}
                {i.name}
              </span>
            ))}
          </div>
        )}
        {notice && <div className="mb-2 text-xs text-muted">{notice}</div>}
        <div className="rounded-2xl border border-line bg-white shadow-[0_2px_10px_rgba(0,0,0,0.04)] focus-within:border-[#d3cfc2]">
          <textarea
            value={input}
            rows={1}
            onChange={(e) => {
              setInput(e.target.value);
              e.target.style.height = "auto";
              e.target.style.height = Math.min(e.target.scrollHeight, 220) + "px";
            }}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }}
            placeholder="Ask about your scan, model or documents…"
            className="block w-full resize-none bg-transparent px-4 pt-3.5 pb-1 text-[15px] outline-none placeholder:text-muted"
          />
          <div className="flex items-center gap-1 px-2 pb-2">
            <input ref={fileInput} type="file" multiple hidden onChange={(e) => { attach([...(e.target.files ?? [])]); e.target.value = ""; }}
              accept=".e57,.las,.laz,.ply,.pcd,.xyz,.pts,.ifc,.pdf,.docx,.txt,.md" />
            <button title="Attach files" onClick={() => fileInput.current?.click()} className="rounded-lg p-2 text-muted hover:bg-canvas hover:text-ink">
              <Paperclip size={17} />
            </button>
            <button title="Use a local file without copying" onClick={linkPath} className="rounded-lg p-2 text-muted hover:bg-canvas hover:text-ink">
              <Link2 size={17} />
            </button>
            <button title="Show reasoning" onClick={() => setThink(!think)}
              className={`flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs ${think ? "bg-accent-soft text-accent" : "text-muted hover:bg-canvas"}`}>
              <Brain size={15} /> Reasoning
            </button>
            <div className="relative ml-auto">
              <button onClick={() => setMenu(!menu)} className="flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs text-muted hover:bg-canvas hover:text-ink">
                {model || "model"} <ChevronDown size={13} />
              </button>
              {menu && (
                <div className="absolute bottom-9 right-0 z-10 w-56 rounded-xl border border-line bg-white p-1 shadow-lg">
                  {(installed.length ? installed : models?.options ?? []).map((o) => (
                    <button key={o.id} onClick={() => { setModel(o.id); setMenu(false); }}
                      className={`block w-full rounded-lg px-3 py-2 text-left text-sm hover:bg-canvas ${o.id === model ? "text-accent" : "text-ink"}`}>
                      {o.id}{!o.installed && <span className="ml-1 text-xs text-muted">(not installed)</span>}
                    </button>
                  ))}
                </div>
              )}
            </div>
            {busy ? (
              <button title="Stop" onClick={() => abort.current?.abort()} className="rounded-xl bg-ink p-2 text-white">
                <Square size={15} fill="white" />
              </button>
            ) : (
              <button title="Send" disabled={!input.trim()} onClick={() => send()}
                className="rounded-xl bg-accent p-2 text-white transition disabled:opacity-40">
                <ArrowUp size={17} />
              </button>
            )}
          </div>
        </div>
        <p className="mt-2 text-center text-[11px] text-muted">Local models can make mistakes. Check measurements against the QA report.</p>
      </div>

      {drag && (
        <div className="pointer-events-none absolute inset-3 flex items-center justify-center rounded-2xl border-2 border-dashed border-accent bg-accent-soft/70 text-accent">
          Drop scans, IFC files or documents
        </div>
      )}
    </div>
  );
}
