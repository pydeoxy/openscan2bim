import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, Check, ChevronRight, Lightbulb, Loader2, ShieldQuestion, X } from "lucide-react";
import type { Block, ChatMessage } from "../api";

export const TOOL_LABELS: Record<string, string> = {
  project_status: "Checking project status",
  run_scan_to_bim: "Running the full scan-to-BIM workflow",
  preprocess_point_cloud: "Preprocessing point cloud",
  segment_point_cloud: "Segmenting point cloud",
  reconstruct_building: "Reconstructing building model",
  get_model: "Reading the building model",
  edit_model_element: "Editing the model",
  export_ifc: "Exporting IFC",
  quality_check: "Checking accuracy",
  point_cloud_info: "Reading point cloud info",
  ifc_overview: "Reading IFC overview",
  ifc_find: "Searching the IFC",
  show_in_viewer: "Opening the 3D viewer",
  list_models: "Listing segmentation models",
  finetune_segmentation: "Fine-tuning segmentation model",
  search_documents: "Searching documents",
};

function Thinking({ block, live }: { block: Extract<Block, { type: "thinking" }>; live: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="my-1.5">
      <button onClick={() => setOpen(!open)} className="flex items-center gap-1.5 text-sm text-muted hover:text-ink">
        <Lightbulb size={14} className={live ? "dot text-accent" : ""} />
        {live ? "Thinking…" : "Thought process"}
        <ChevronRight size={14} className={`transition-transform ${open ? "rotate-90" : ""}`} />
      </button>
      {open && (
        <div className="mt-1.5 max-h-72 overflow-y-auto whitespace-pre-wrap border-l-2 border-line pl-3 text-[13px] leading-relaxed text-muted scroll-thin">
          {block.text}
        </div>
      )}
    </div>
  );
}

function Tool({ block }: { block: Extract<Block, { type: "tool" }> }) {
  const [open, setOpen] = useState(false);
  const running = block.result === undefined;
  let summary = "";
  if (block.result) {
    try {
      const r = JSON.parse(block.result);
      summary = r.error ? r.error : r.summary ?? r.cancelled ?? "";
    } catch {
      summary = "";
    }
  }
  const last = block.progress?.[block.progress.length - 1];
  return (
    <div className="my-2 overflow-hidden rounded-xl border border-line bg-white">
      <button onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 px-3 py-2 text-left text-sm hover:bg-canvas">
        {running ? <Loader2 size={15} className="animate-spin text-accent" /> : block.error ? (
          <AlertTriangle size={15} className="text-amber-600" />
        ) : (
          <Check size={15} className="text-emerald-600" />
        )}
        <span className="font-medium text-ink">{TOOL_LABELS[block.name] ?? block.name}</span>
        <span className="truncate text-muted">{running ? last ?? "" : summary}</span>
        <ChevronRight size={14} className={`ml-auto shrink-0 text-muted transition-transform ${open ? "rotate-90" : ""}`} />
      </button>
      {open && (
        <div className="space-y-2 border-t border-line bg-canvas px-3 py-2 font-mono text-[12px] text-muted">
          <div><span className="text-ink">{block.name}</span>({Object.keys(block.args).length ? JSON.stringify(block.args) : ""})</div>
          {block.progress && block.progress.length > 0 && (
            <div className="whitespace-pre-wrap">{block.progress.map((p) => `› ${p}`).join("\n")}</div>
          )}
          {block.result && <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-all scroll-thin">{pretty(block.result)}</pre>}
        </div>
      )}
    </div>
  );
}

function pretty(s: string) {
  try {
    return JSON.stringify(JSON.parse(s), null, 2);
  } catch {
    return s;
  }
}

export function Markdown({ text }: { text: string }) {
  return (
    <div className="answer prose prose-stone max-w-none prose-headings:font-sans prose-headings:font-semibold prose-p:my-2 prose-li:my-0.5 prose-table:my-3 prose-th:bg-sidebar prose-th:px-2 prose-td:px-2 prose-pre:bg-[#2b2a27]">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
    </div>
  );
}

export function MessageView({ msg, live, onApprove }: { msg: ChatMessage; live: boolean; onApprove?: (ok: boolean) => void }) {
  if (msg.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl bg-user px-4 py-2.5 text-[15px] text-ink">{msg.content}</div>
      </div>
    );
  }
  if (msg.role === "approval") {
    return (
      <div className="rounded-xl border border-accent/40 bg-accent-soft/60 p-4">
        <div className="flex items-center gap-2 text-sm font-medium text-ink">
          <ShieldQuestion size={16} className="text-accent" /> Approval needed
        </div>
        <p className="mt-1 text-sm text-ink">{msg.message}</p>
        {!msg.answered && onApprove && (
          <div className="mt-3 flex gap-2">
            <button onClick={() => onApprove(true)} className="flex items-center gap-1 rounded-lg bg-ink px-3 py-1.5 text-sm text-white hover:bg-black">
              <Check size={14} /> Approve
            </button>
            <button onClick={() => onApprove(false)} className="flex items-center gap-1 rounded-lg border border-line bg-white px-3 py-1.5 text-sm hover:bg-canvas">
              <X size={14} /> Decline
            </button>
          </div>
        )}
      </div>
    );
  }
  const lastIdx = msg.blocks.length - 1;
  return (
    <div className="group">
      {msg.blocks.map((b, i) =>
        b.type === "thinking" ? (
          <Thinking key={i} block={b} live={live && i === lastIdx} />
        ) : b.type === "tool" ? (
          <Tool key={i} block={b} />
        ) : (
          <Markdown key={i} text={b.text} />
        ),
      )}
      {live && msg.blocks.length === 0 && (
        <div className="flex items-center gap-1 py-2 text-accent">
          <span className="dot">●</span><span className="dot [animation-delay:0.2s]">●</span><span className="dot [animation-delay:0.4s]">●</span>
        </div>
      )}
      {msg.error && (
        <div className="mt-2 flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
          <AlertTriangle size={16} className="mt-0.5 shrink-0" /> {msg.error}
        </div>
      )}
      {!live && msg.seconds !== undefined && (
        <div className="mt-1 text-xs text-muted opacity-0 transition-opacity group-hover:opacity-100">{msg.seconds}s</div>
      )}
    </div>
  );
}
