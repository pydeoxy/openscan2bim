import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Box, Layers, Maximize2 } from "lucide-react";

type Manifest = {
  origin: number[] | null;
  points: number | null;
  layers: string[];
  meshes: { id: string; name: string; elements: number; triangles: number }[];
};

const LAYER_NAMES: Record<string, string> = { rgb: "Scan colours", height: "Height", labels: "Segmentation", deviation: "Deviation" };
const LEGEND: Record<string, [string, string][]> = {
  labels: [
    ["ceiling", "#ff0000"], ["floor", "#00ff00"], ["wall", "#0000ff"], ["beam", "#ffff00"], ["column", "#ff00ff"],
    ["window", "#00ffff"], ["door", "#808080"], ["table", "#ff8000"], ["chair", "#8000ff"], ["sofa", "#80ff80"],
    ["bookcase", "#8080ff"], ["board", "#ff8080"], ["clutter", "#000000"],
  ],
  deviation: [["0 mm", "#00ff00"], ["25 mm", "#ffff00"], ["≥ 50 mm", "#ff0000"], ["not modelled", "#8c8c8c"]],
};

export type ViewerFocus = { layer?: string; mesh?: string; nonce: number };

export default function Viewer3D({ projectId, focus }: { projectId: string; focus: ViewerFocus }) {
  const host = useRef<HTMLDivElement>(null);
  const three = useRef<{
    renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.PerspectiveCamera; controls: OrbitControls;
    points?: THREE.Points; meshes: Map<string, THREE.Mesh>;
  } | null>(null);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [layer, setLayer] = useState<string>("rgb");
  const [visibleMeshes, setVisibleMeshes] = useState<Record<string, boolean>>({});
  const [showPoints, setShowPoints] = useState(true);
  const [pointSize, setPointSize] = useState(0.02);
  const [loading, setLoading] = useState("");
  const [hideCeilings, setHideCeilings] = useState(true);
  const base = `/api/projects/${projectId}/viewer`;

  // Scene setup once per mount.
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xf4f2ec);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 2000);
    camera.up.set(0, 0, 1);
    camera.position.set(15, -15, 12);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x888877, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.2);
    sun.position.set(5, -8, 12);
    scene.add(sun);
    const grid = new THREE.GridHelper(60, 60, 0xd8d4c8, 0xe8e5dc);
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);
    three.current = { renderer, scene, camera, controls, meshes: new Map() };

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();
    let raf = 0;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      three.current = null;
    };
  }, [projectId]);

  // (Re)load manifest when asked to focus on something new.
  useEffect(() => {
    let cancelled = false;
    fetch(`${base}/manifest.json`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((m: Manifest | null) => {
        if (cancelled || !m) return;
        // A focus event means a stage just (re)wrote its buffers: drop cached copies.
        const t = three.current;
        if (t && focus.mesh && t.meshes.has(focus.mesh)) {
          const old = t.meshes.get(focus.mesh)!;
          t.scene.remove(old);
          old.geometry.dispose();
          t.meshes.delete(focus.mesh);
        }
        if (t && focus.layer === "rgb" && t.points) {
          t.scene.remove(t.points);
          t.points.geometry.dispose();
          t.points = undefined;
        }
        setManifest(m);
        if (focus.layer && m.layers.includes(focus.layer)) setLayer(focus.layer);
        else if (!m.layers.includes(layer) && m.layers.length) setLayer(m.layers[0]);
        if (focus.mesh) setVisibleMeshes((v) => ({ ...v, [focus.mesh!]: true }));
        if (focus.layer) setShowPoints(true);
      });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus.nonce, projectId]);

  // Points geometry + colour layer.
  useEffect(() => {
    const t = three.current;
    if (!t || !manifest?.points) return;
    let cancelled = false;
    (async () => {
      setLoading("Loading points…");
      if (!t.points) {
        const buf = await fetch(`${base}/points.f32`, { cache: "no-store" }).then((r) => r.arrayBuffer());
        if (cancelled) return;
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buf), 3));
        g.computeBoundingSphere();
        const mat = new THREE.PointsMaterial({ size: pointSize, vertexColors: true, sizeAttenuation: true });
        t.points = new THREE.Points(g, mat);
        t.scene.add(t.points);
        frame(t, g.boundingSphere!);
      }
      const cbuf = await fetch(`${base}/${layer}.u8`, { cache: "no-store" }).then((r) => r.arrayBuffer());
      if (cancelled || !t.points) return;
      t.points.geometry.setAttribute("color", new THREE.BufferAttribute(new Uint8Array(cbuf), 3, true));
      setLoading("");
    })().catch(() => setLoading(""));
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [manifest, layer]);

  // Meshes on demand.
  useEffect(() => {
    const t = three.current;
    if (!t || !manifest) return;
    for (const m of manifest.meshes) {
      const want = !!visibleMeshes[m.id];
      const have = t.meshes.get(m.id);
      if (have) have.visible = want;
      if (want && !have) {
        setLoading(`Loading ${m.name}…`);
        Promise.all([
          fetch(`${base}/${m.id}.mesh.f32`, { cache: "no-store" }).then((r) => r.arrayBuffer()),
          fetch(`${base}/${m.id}.mesh.u32`, { cache: "no-store" }).then((r) => r.arrayBuffer()),
          fetch(`${base}/${m.id}.mesh.json`, { cache: "no-store" }).then((r) => r.json()),
        ]).then(([pos, idx, meta]) => {
          const g = new THREE.BufferGeometry();
          const p = new Float32Array(pos);
          const index = new Uint32Array(idx);
          // Per-vertex colours from per-element colours.
          const col = new Float32Array(p.length);
          for (const e of meta.elements as { start: number; count: number; color: number[] }[]) {
            for (let k = e.start; k < e.start + e.count; k++) {
              const v = index[k] * 3;
              col[v] = e.color[0]; col[v + 1] = e.color[1]; col[v + 2] = e.color[2];
            }
          }
          g.setAttribute("position", new THREE.BufferAttribute(p, 3));
          g.setAttribute("color", new THREE.BufferAttribute(col, 3));
          g.setIndex(new THREE.BufferAttribute(index, 1));
          // Group 1 = ceilings/roofs, which hide the interior from above; toggled separately.
          for (const e of meta.elements as { start: number; count: number; class: string }[]) {
            g.addGroup(e.start, e.count, /Covering|Roof/.test(e.class) ? 1 : 0);
          }
          g.computeVertexNormals();
          g.computeBoundingSphere();
          const mat = () => new THREE.MeshStandardMaterial({
            vertexColors: true, transparent: true, opacity: 0.85, side: THREE.DoubleSide, roughness: 0.9,
          });
          const ceilingMat = mat();
          ceilingMat.visible = !hideCeilings;
          const mesh = new THREE.Mesh(g, [mat(), ceilingMat]);
          t.scene.add(mesh);
          t.meshes.set(m.id, mesh);
          if (!t.points) frame(t, g.boundingSphere!);
          setLoading("");
        }).catch(() => setLoading(""));
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [manifest, visibleMeshes]);

  useEffect(() => {
    three.current?.meshes.forEach((m) => {
      (m.material as THREE.Material[])[1].visible = !hideCeilings;
    });
  }, [hideCeilings]);

  useEffect(() => {
    const t = three.current;
    if (t?.points) {
      (t.points.material as THREE.PointsMaterial).size = pointSize;
      t.points.visible = showPoints;
    }
  }, [pointSize, showPoints]);

  const empty = manifest && !manifest.points && manifest.meshes.length === 0;
  return (
    <div className="relative h-full w-full">
      <div ref={host} className="absolute inset-0" />
      {(!manifest || empty) && (
        <div className="absolute inset-0 flex items-center justify-center text-sm text-muted">
          Nothing to show yet. Attach a scan or IFC and ask the assistant to process it.
        </div>
      )}
      {manifest && !empty && (
        <div className="absolute left-3 top-3 w-56 rounded-xl border border-line bg-white/90 p-3 text-xs shadow-sm backdrop-blur">
          {manifest.points ? (
            <>
              <div className="mb-1.5 flex items-center gap-1.5 font-medium text-ink">
                <Layers size={13} /> Point cloud
                <input type="checkbox" className="ml-auto accent-accent" checked={showPoints} onChange={(e) => setShowPoints(e.target.checked)} />
              </div>
              <div className="flex flex-wrap gap-1">
                {manifest.layers.map((l) => (
                  <button key={l} onClick={() => setLayer(l)}
                    className={`rounded-md px-2 py-0.5 ${l === layer ? "bg-accent text-white" : "bg-sidebar text-ink hover:bg-line"}`}>
                    {LAYER_NAMES[l] ?? l}
                  </button>
                ))}
              </div>
              <label className="mt-2 flex items-center gap-2 text-muted">
                size
                <input type="range" min={0.005} max={0.08} step={0.005} value={pointSize}
                  onChange={(e) => setPointSize(parseFloat(e.target.value))} className="w-full accent-accent" />
              </label>
              {LEGEND[layer] && (
                <div className="mt-2 grid grid-cols-2 gap-x-2 gap-y-0.5">
                  {LEGEND[layer].map(([n, c]) => (
                    <span key={n} className="flex items-center gap-1 text-muted">
                      <span className="inline-block h-2.5 w-2.5 rounded-sm border border-black/10" style={{ background: c }} />{n}
                    </span>
                  ))}
                </div>
              )}
            </>
          ) : null}
          {manifest.meshes.length > 0 && (
            <div className={manifest.points ? "mt-3 border-t border-line pt-2" : ""}>
              <div className="mb-1 flex items-center gap-1.5 font-medium text-ink"><Box size={13} /> IFC models
                <label className="ml-auto flex items-center gap-1 font-normal text-muted">
                  <input type="checkbox" className="accent-accent" checked={hideCeilings} onChange={(e) => setHideCeilings(e.target.checked)} />hide ceilings
                </label>
              </div>
              {manifest.meshes.map((m) => (
                <label key={m.id} className="flex items-center gap-2 py-0.5 text-ink">
                  <input type="checkbox" className="accent-accent" checked={!!visibleMeshes[m.id]}
                    onChange={(e) => setVisibleMeshes((v) => ({ ...v, [m.id]: e.target.checked }))} />
                  <span className="truncate">{m.name === "reconstructed" ? "Reconstructed (scan)" : m.name}</span>
                  <span className="ml-auto text-muted">{m.elements}</span>
                </label>
              ))}
            </div>
          )}
        </div>
      )}
      <div className="absolute bottom-3 left-3 flex items-center gap-2 text-xs text-muted">
        {loading && <span className="rounded-md bg-white/90 px-2 py-1">{loading}</span>}
      </div>
      <button title="Fit view" className="absolute bottom-3 right-3 rounded-lg border border-line bg-white/90 p-2 text-muted hover:text-ink"
        onClick={() => {
          const t = three.current;
          const s = t?.points?.geometry.boundingSphere ?? [...(t?.meshes.values() ?? [])][0]?.geometry.boundingSphere;
          if (t && s) frame(t, s);
        }}>
        <Maximize2 size={14} />
      </button>
    </div>
  );
}

function frame(t: { camera: THREE.PerspectiveCamera; controls: OrbitControls }, s: THREE.Sphere) {
  const r = Math.max(s.radius, 1);
  t.controls.target.copy(s.center);
  t.camera.position.set(s.center.x + r * 1.1, s.center.y - r * 1.3, s.center.z + r * 1.1);
  t.camera.near = r / 500;
  t.camera.far = r * 50;
  t.camera.updateProjectionMatrix();
}
