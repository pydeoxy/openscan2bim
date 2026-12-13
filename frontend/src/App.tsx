import { useCallback, useEffect, useRef, useState } from "react";
import { PanelLeftOpen, PanelRightOpen } from "lucide-react";
import { api, type AgentEvent, type Health, type ModelOptions, type ProjectInfo, type ProjectSummary } from "./api";
import Sidebar from "./components/Sidebar";
import Chat from "./components/Chat";
import Panel, { type PanelTab } from "./components/Panel";
import type { ViewerFocus } from "./components/Viewer3D";

export default function App() {
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [current, setCurrent] = useState<string | null>(() => location.hash.slice(1) || null);
  const [info, setInfo] = useState<ProjectInfo | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<ModelOptions | null>(null);
  const [sidebar, setSidebar] = useState(true);
  const [panel, setPanel] = useState(false);
  const [tab, setTab] = useState<PanelTab>("3d");
  const [focus, setFocus] = useState<ViewerFocus>({ nonce: 0 });
  const [panelWidth, setPanelWidth] = useState(() => Math.round(window.innerWidth * 0.42));
  const dragging = useRef(false);

  const refreshProjects = useCallback(() => api.projects().then(setProjects), []);
  const refreshInfo = useCallback(() => {
    if (current) api.project(current).then(setInfo).catch(() => setInfo(null));
  }, [current]);

  useEffect(() => {
    refreshProjects();
    api.models().then(setModels).catch(() => {});
    const h = () => api.health().then(setHealth).catch(() => setHealth(null));
    h();
    const t = setInterval(h, 15000);
    return () => clearInterval(t);
  }, [refreshProjects]);

  useEffect(() => {
    if (current) location.hash = current;
    setInfo(null);
    setPanel(false);
    setFocus({ nonce: Date.now() });
    refreshInfo();
  }, [current, refreshInfo]);

  useEffect(() => {
    const move = (e: MouseEvent) => {
      if (dragging.current) setPanelWidth(Math.min(Math.max(window.innerWidth - e.clientX, 320), window.innerWidth - 420));
    };
    const up = () => (dragging.current = false);
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    return () => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); };
  }, []);

  async function newProject() {
    const p = await api.createProject();
    await refreshProjects();
    setCurrent(p.id);
  }

  // Ensure there is always a project to chat in.
  useEffect(() => {
    if (!current && projects.length === 0) return;
    if (current && projects.length && !projects.some((p) => p.id === current)) setCurrent(projects[0]?.id ?? null);
  }, [projects, current]);

  function onArtifact(e: Extract<AgentEvent, { type: "artifact" }>) {
    setPanel(true);
    if (e.kind === "viewer") {
      setTab("3d");
      setFocus({ layer: e.target === "pointcloud" ? (e.layer as string) : undefined, mesh: e.target === "mesh" ? (e.mesh as string) : undefined, nonce: Date.now() + Math.random() });
    } else if (e.kind === "image") setTab("plan");
    else if (e.kind === "report") setTab("report");
    else if (e.kind === "download") setTab("files");
    refreshInfo();
  }

  return (
    <div className="flex h-full">
      {sidebar ? (
        <Sidebar projects={projects} current={current} health={health} onSelect={setCurrent} onNew={newProject}
          onRename={async (id, t) => { await api.rename(id, t); refreshProjects(); }}
          onDelete={async (id) => { await api.remove(id); if (id === current) setCurrent(null); refreshProjects(); }}
          onCollapse={() => setSidebar(false)} />
      ) : (
        <button title="Show sidebar" onClick={() => setSidebar(true)} className="absolute left-3 top-3 z-10 rounded-md p-1.5 text-muted hover:bg-sidebar hover:text-ink">
          <PanelLeftOpen size={18} />
        </button>
      )}

      <main className="relative flex min-w-0 flex-1">
        {current ? (
          <Chat key={current} projectId={current} info={info} models={models} onArtifact={onArtifact}
            onChanged={() => { refreshInfo(); refreshProjects(); }} />
        ) : (
          <div className="flex flex-1 flex-col items-center justify-center gap-4 text-center">
            <h1 className="font-serif text-4xl text-ink">Scan to BIM, on your own machine.</h1>
            <p className="max-w-md text-muted">Point clouds in, IFC out, with a local reasoning assistant that explains every step.</p>
            <button onClick={newProject} className="rounded-xl bg-accent px-4 py-2 text-white">Start a project</button>
          </div>
        )}
        {current && !panel && (
          <button title="Open panel" onClick={() => setPanel(true)} className="absolute right-3 top-3 rounded-md p-1.5 text-muted hover:bg-sidebar hover:text-ink">
            <PanelRightOpen size={18} />
          </button>
        )}
      </main>

      {current && panel && (
        <>
          <div onMouseDown={() => (dragging.current = true)} className="w-1 cursor-col-resize bg-transparent hover:bg-accent/30" />
          <div style={{ width: panelWidth }} className="h-full shrink-0">
            <Panel projectId={current} info={info} tab={tab} setTab={setTab} focus={focus} onClose={() => setPanel(false)} />
          </div>
        </>
      )}
    </div>
  );
}
