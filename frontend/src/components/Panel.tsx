import { useEffect, useState } from "react";
import { Box, Download, FileText, Map, X } from "lucide-react";
import type { ProjectInfo } from "../api";
import Viewer3D, { type ViewerFocus } from "./Viewer3D";
import { Markdown } from "./Message";

export type PanelTab = "3d" | "plan" | "report" | "files";

type Props = { projectId: string; info: ProjectInfo | null; tab: PanelTab; setTab: (t: PanelTab) => void; focus: ViewerFocus; onClose: () => void };

export default function Panel({ projectId, info, tab, setTab, focus, onClose }: Props) {
  const [report, setReport] = useState("");
  const stamp = focus.nonce;
  useEffect(() => {
    if (tab === "report" && info?.files.report)
      fetch(`/api/projects/${projectId}/files/report?t=${stamp}`).then((r) => r.text()).then(setReport);
  }, [tab, info, projectId, stamp]);

  const tabs: [PanelTab, string, typeof Box][] = [["3d", "3D", Box], ["plan", "Plan", Map], ["report", "Report", FileText], ["files", "Files", Download]];
  const stages = info?.status.stages ?? {};
  return (
    <section className="flex h-full min-w-0 flex-col border-l border-line bg-panel">
      <div className="flex items-center gap-1 border-b border-line px-3 py-2">
        {tabs.map(([id, label, Icon]) => (
          <button key={id} onClick={() => setTab(id)}
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm ${tab === id ? "bg-sidebar text-ink" : "text-muted hover:text-ink"}`}>
            <Icon size={14} /> {label}
          </button>
        ))}
        <button title="Close panel" onClick={onClose} className="ml-auto rounded-md p-1.5 text-muted hover:bg-sidebar hover:text-ink"><X size={16} /></button>
      </div>
      <div className="relative min-h-0 flex-1">
        <div className={tab === "3d" ? "absolute inset-0" : "hidden"}>
          <Viewer3D projectId={projectId} focus={focus} />
        </div>
        {tab === "plan" && (
          <div className="h-full overflow-auto p-4 scroll-thin">
            {info?.files.plan ? <img src={`/api/projects/${projectId}/files/plan?t=${stamp}`} className="mx-auto max-w-full" alt="Floor plan" />
              : <Empty text="The floor plan appears after reconstruction." />}
          </div>
        )}
        {tab === "report" && (
          <div className="h-full overflow-auto px-6 py-4 scroll-thin">
            {info?.files.report ? <Markdown text={report} /> : <Empty text="The QA report appears after the quality check." />}
          </div>
        )}
        {tab === "files" && (
          <div className="h-full space-y-5 overflow-auto p-5 text-sm scroll-thin">
            <div>
              <h3 className="mb-2 font-medium text-ink">Outputs</h3>
              {[["ifc", "IFC4 model (.ifc)"], ["model", "Editable model (.json)"], ["report", "QA report (.md)"], ["plan", "Floor plan (.png)"], ["qa", "Deviation statistics (.json)"]].map(([k, label]) => (
                <a key={k} href={info?.files[k] ? `/api/projects/${projectId}/files/${k}` : undefined} download
                  className={`mb-1 flex items-center gap-2 rounded-lg border border-line px-3 py-2 ${info?.files[k] ? "text-ink hover:bg-canvas" : "pointer-events-none text-muted/60"}`}>
                  <Download size={14} /> {label}
                </a>
              ))}
            </div>
            <div>
              <h3 className="mb-2 font-medium text-ink">Pipeline</h3>
              {["preprocessed", "segmented", "model", "ifc", "qa"].map((s) => (
                <div key={s} className="mb-1.5 flex gap-2">
                  <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${stages[s] ? (stages[s].stale ? "bg-amber-400" : "bg-emerald-500") : "bg-line"}`} />
                  <div><div className="capitalize text-ink">{s}{stages[s]?.stale ? " (outdated)" : ""}</div>
                    {stages[s] && <div className="text-xs text-muted">{stages[s].summary}</div>}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

function Empty({ text }: { text: string }) {
  return <div className="flex h-full items-center justify-center text-sm text-muted">{text}</div>;
}
