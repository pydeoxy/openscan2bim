import { useState } from "react";
import { Cpu, MessageSquare, PanelLeftClose, Pencil, Plus, Trash2 } from "lucide-react";
import type { Health, ProjectSummary } from "../api";

type Props = {
  projects: ProjectSummary[];
  current: string | null;
  health: Health | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
  onCollapse: () => void;
};

function group(ts: number) {
  const d = (Date.now() / 1000 - ts) / 86400;
  return d < 1 ? "Today" : d < 7 ? "Previous 7 days" : "Older";
}

export default function Sidebar({ projects, current, health, onSelect, onNew, onRename, onDelete, onCollapse }: Props) {
  const [editing, setEditing] = useState<string | null>(null);
  const groups: Record<string, ProjectSummary[]> = {};
  projects.forEach((p) => (groups[group(p.updated)] ??= []).push(p));

  return (
    <aside className="flex h-full w-64 shrink-0 flex-col border-r border-line bg-sidebar">
      <div className="flex items-center gap-2 px-4 pb-2 pt-4">
        <Logo />
        <span className="font-serif text-lg text-ink">OpenScan2BIM</span>
        <button title="Hide sidebar" onClick={onCollapse} className="ml-auto rounded-md p-1 text-muted hover:bg-line hover:text-ink">
          <PanelLeftClose size={16} />
        </button>
      </div>
      <div className="px-3 py-2">
        <button onClick={onNew} className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-sm font-medium text-accent hover:bg-line/70">
          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-accent text-white"><Plus size={15} /></span>
          New project
        </button>
      </div>
      <nav className="flex-1 overflow-y-auto px-3 scroll-thin">
        {Object.entries(groups).map(([g, items]) => (
          <div key={g} className="mb-3">
            <div className="px-2 pb-1 pt-2 text-xs text-muted">{g}</div>
            {items.map((p) => (
              <div key={p.id}
                className={`group flex items-center gap-2 rounded-lg px-2 py-1.5 text-sm ${p.id === current ? "bg-line/80 text-ink" : "text-ink/85 hover:bg-line/50"}`}>
                <MessageSquare size={14} className="shrink-0 text-muted" />
                {editing === p.id ? (
                  <input autoFocus defaultValue={p.title} className="min-w-0 flex-1 rounded bg-white px-1 outline-none"
                    onBlur={(e) => { onRename(p.id, e.target.value); setEditing(null); }}
                    onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); if (e.key === "Escape") setEditing(null); }} />
                ) : (
                  <button onClick={() => onSelect(p.id)} className="min-w-0 flex-1 truncate text-left">{p.title}</button>
                )}
                <button title="Rename" onClick={() => setEditing(p.id)} className="hidden text-muted hover:text-ink group-hover:block"><Pencil size={13} /></button>
                <button title="Delete" onClick={() => { if (confirm(`Delete "${p.title}" and its files?`)) onDelete(p.id); }}
                  className="hidden text-muted hover:text-red-700 group-hover:block"><Trash2 size={13} /></button>
              </div>
            ))}
          </div>
        ))}
      </nav>
      <div className="border-t border-line px-4 py-3 text-xs text-muted">
        <div className="flex items-center gap-2">
          <span className={`h-2 w-2 rounded-full ${health?.ollama ? "bg-emerald-500" : "bg-red-500"}`} />
          {health?.ollama ? "Local model server running" : "Ollama not reachable"}
        </div>
        {health?.gpu && (
          <div className="mt-1 flex items-center gap-2"><Cpu size={12} />{health.gpu.name.replace("NVIDIA ", "")} · {health.gpu.free_gb}/{health.gpu.total_gb} GB free</div>
        )}
      </div>
    </aside>
  );
}

export function Logo({ size = 22 }: { size?: number }) {
  // A point cloud resolving into a box: the scan-to-BIM idea.
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden>
      <path d="M12 3 20 7.5v9L12 21 4 16.5v-9L12 3Z" stroke="#c96442" strokeWidth="1.6" strokeLinejoin="round" />
      <path d="M12 12 20 7.5M12 12v9M12 12 4 7.5" stroke="#c96442" strokeWidth="1.6" />
      <circle cx="6" cy="20" r="1" fill="#c96442" /><circle cx="3" cy="13" r="0.8" fill="#c96442" /><circle cx="20.5" cy="20" r="0.8" fill="#c96442" />
    </svg>
  );
}
