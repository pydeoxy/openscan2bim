"""Agent tools. Each one acts on the conversation's project (configurable ``project_id``).

Tools stream progress and UI artifacts through LangGraph's custom stream writer and return a
compact JSON string for the model. Expected failures come back as ``{"error": ...}`` so the
model can explain or recover instead of crashing the run.
"""

from __future__ import annotations

import functools
import json
from typing import Annotated, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from openscan2bim import pipeline as P
from openscan2bim.workspace import load_project


def _emit(event: dict) -> None:
    try:
        get_stream_writer()(event)
    except Exception:  # outside a graph run (tests, CLI)
        pass


def _project(config: RunnableConfig):
    return load_project(config["configurable"]["project_id"])


def _progress(tool_name: str):
    return lambda msg: _emit({"type": "progress", "tool": tool_name, "message": msg})


def _artifact(kind: str, **data) -> None:
    _emit({"type": "artifact", "kind": kind, **data})


def _result(obj) -> str:
    text = json.dumps(obj, default=str, ensure_ascii=False)
    return text if len(text) < 6000 else text[:6000] + "... (truncated)"


def guarded(fn):
    """Turn StageError/KeyError/IO errors into a tool result the model can act on."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except P.StageError as e:
            return _result({"error": str(e)})
        except (FileNotFoundError, ValueError, KeyError) as e:
            return _result({"error": f"{type(e).__name__}: {e}"})

    return wrapper


# ------------------------------------------------------------------------------------------
@tool
@guarded
def project_status(config: RunnableConfig) -> str:
    """Show the files attached to this project and which scan-to-BIM stages are done (and their results)."""
    return _result(_project(config).status())


@tool
@guarded
def run_scan_to_bim(config: RunnableConfig, checkpoint: str | None = None) -> str:
    """Run the complete scan-to-BIM workflow on the attached point cloud: preprocess -> semantic segmentation
    -> parametric reconstruction -> IFC4 export -> quality check. Takes about 1 minute for a room-sized scan."""
    pr = _project(config)
    out = P.run_full(pr, checkpoint, progress=_progress("run_scan_to_bim"))
    _artifact("viewer", target="pointcloud", layer="labels")
    _artifact("viewer", target="mesh", mesh="reconstructed")
    _artifact("image", name="Floor plan", url=f"/api/projects/{pr.id}/files/plan")
    _artifact("report", name="QA report", url=f"/api/projects/{pr.id}/files/report")
    return _result(out)


@tool
@guarded
def preprocess_point_cloud(config: RunnableConfig, voxel_size_cm: float = 2.0) -> str:
    """Load the attached point cloud, downsample it (voxel size in cm), remove outliers, estimate normals and
    level/align it with the main wall directions. First step of the workflow."""
    pr = _project(config)
    out = P.preprocess(pr, voxel=voxel_size_cm / 100, progress=_progress("preprocess_point_cloud"))
    _artifact("viewer", target="pointcloud", layer="rgb")
    return _result(out)


@tool
@guarded
def segment_point_cloud(config: RunnableConfig, checkpoint: str | None = None) -> str:
    """Classify every point into ceiling, floor, wall, beam, column, window, door, table, chair, sofa,
    bookcase, board or clutter with the PointNet++ model. Optional checkpoint name (see list_models)."""
    pr = _project(config)
    out = P.segment(pr, checkpoint, progress=_progress("segment_point_cloud"))
    _artifact("viewer", target="pointcloud", layer="labels")
    return _result(out)


@tool
@guarded
def reconstruct_building(
    config: RunnableConfig,
    default_wall_thickness: float | None = None,
    min_wall_length: float | None = None,
    max_wall_thickness: float | None = None,
) -> str:
    """Build the parametric building model (storeys, walls with thickness, doors/windows, slabs, ceilings,
    columns, beams, furniture) from the processed point cloud. Optional parameters in metres."""
    pr = _project(config)
    params = {k: v for k, v in {"default_thickness": default_wall_thickness, "min_wall_length": min_wall_length,
                                "max_wall_thickness": max_wall_thickness}.items() if v is not None}
    out = P.reconstruct(pr, params, progress=_progress("reconstruct_building"))
    _artifact("image", name="Floor plan", url=f"/api/projects/{pr.id}/files/plan")
    return _result(out)


@tool
@guarded
def get_model(config: RunnableConfig,
              element_type: Literal["all", "walls", "openings", "slabs", "elements", "storeys"] = "all") -> str:
    """List the reconstructed model's elements with ids and dimensions (metres), e.g. to answer questions
    about wall lengths or before editing an element."""
    m = P.load_model(_project(config))
    d = m.to_dict()
    d.pop("to_source", None)
    if element_type != "all":
        d = {element_type: d[element_type]}
    for w in d.get("walls", []):
        w["length"] = round(((w["end"][0] - w["start"][0]) ** 2 + (w["end"][1] - w["start"][1]) ** 2) ** 0.5, 3)
    return _result(d)


@tool
@guarded
def edit_model_element(config: RunnableConfig, element_id: str,
                       changes: Annotated[dict | None, "attribute -> new value, e.g. {\"thickness\": 0.3}"] = None,
                       delete: bool = False) -> str:
    """Correct the reconstructed model: change attributes of one element by id (e.g. W3 thickness/height,
    O1 kind/width/height, FS0 thickness) or delete it. Re-export the IFC afterwards."""
    return _result(P.edit_model(_project(config), element_id, changes, delete))


@tool
@guarded
def export_ifc(config: RunnableConfig) -> str:
    """Write the reconstructed model to an IFC4 file (walls, openings, doors, windows, slabs, ceilings,
    spaces, columns, beams, furniture with confidence property sets)."""
    pr = _project(config)
    out = P.export_ifc(pr, progress=_progress("export_ifc"))
    _artifact("viewer", target="mesh", mesh="reconstructed")
    _artifact("download", name="model.ifc", url=f"/api/projects/{pr.id}/files/ifc")
    return _result(out)


@tool
@guarded
def quality_check(config: RunnableConfig) -> str:
    """Compare the scan with the IFC model: deviation statistics, USIBD level of accuracy (LOA) and the
    elements that fit worst. Writes a Markdown report."""
    pr = _project(config)
    out = P.quality_check(pr, progress=_progress("quality_check"))
    _artifact("viewer", target="pointcloud", layer="deviation")
    _artifact("report", name="QA report", url=f"/api/projects/{pr.id}/files/report")
    return _result(out)


@tool
@guarded
def point_cloud_info(config: RunnableConfig) -> str:
    """Point count, extent and class distribution of the processed point cloud."""
    return _result(P.cloud_stats(_project(config)))


@tool
@guarded
def ifc_overview(config: RunnableConfig, which: Literal["uploaded", "reconstructed"] = "uploaded") -> str:
    """Summarise an IFC file: schema, project name, storeys and the number of elements per IFC class.
    'uploaded' = the design IFC the user attached, 'reconstructed' = the model built from the scan."""
    return _result(P.ifc_summary(_project(config), which))


@tool
@guarded
def ifc_find(config: RunnableConfig, ifc_class: str, which: Literal["uploaded", "reconstructed"] = "uploaded",
             name_contains: str | None = None) -> str:
    """Find IFC entities by class (e.g. IfcWindow, IfcDoor, IfcWall, IfcSpace), optionally filtered by
    name. Returns the count plus names, storeys and property sets of the first matches."""
    return _result(P.ifc_query(_project(config), ifc_class, which, name_contains))


@tool
@guarded
def show_in_viewer(config: RunnableConfig,
                   what: Literal["scan", "segmentation", "deviation", "uploaded_ifc", "reconstructed_ifc"]) -> str:
    """Open the 3D viewer panel on the scan (original colours), the segmentation, the deviation heat map,
    the uploaded IFC or the reconstructed IFC."""
    pr = _project(config)
    if what in {"uploaded_ifc", "reconstructed_ifc"}:
        which = "uploaded" if what == "uploaded_ifc" else "reconstructed"
        out = P.ifc_view(pr, which)
        mesh = "reconstructed" if which == "reconstructed" else \
            "".join(c if c.isalnum() else "_" for c in pr.latest_input("ifc")["name"].rsplit(".", 1)[0])
        _artifact("viewer", target="mesh", mesh=mesh)
        return _result(out)
    layer = {"scan": "rgb", "segmentation": "labels", "deviation": "deviation"}[what]
    _artifact("viewer", target="pointcloud", layer=layer)
    return _result({"summary": f"Viewer opened on the {what} layer."})


@tool
@guarded
def list_models(config: RunnableConfig) -> str:
    """List available segmentation checkpoints and the one this project uses."""
    pr = _project(config)
    from openscan2bim.config import get_settings

    return _result({"checkpoints": P.list_checkpoints(),
                    "active": pr.settings.get("checkpoint") or get_settings().default_checkpoint})


@tool
@guarded
def finetune_segmentation(config: RunnableConfig, epochs: int = 30) -> str:
    """Fine-tune the segmentation network on this project's own scan so it recognises this building better.
    Training labels come from the reconstruction (reconstructed first if needed); an attached design IFC is
    used as extra evidence but is not required. Call it directly when the user asks for fine-tuning/training:
    the app itself shows the user an approve/decline dialog, so do not ask for confirmation or for the number
    of epochs first (default 30 epochs, ~5-10 minutes of GPU). Afterwards run segmentation again."""
    decision = interrupt({"type": "approval", "action": "finetune_segmentation",
                          "message": f"Fine-tune the segmentation model for {epochs} epochs on this scan? "
                                     "This takes the GPU for roughly 5-10 minutes."})
    if not (decision is True or (isinstance(decision, dict) and decision.get("approved"))):
        return _result({"cancelled": "The user declined fine-tuning."})
    return _result(P.finetune(_project(config), epochs, progress=_progress("finetune_segmentation")))


@tool
@guarded
def search_documents(config: RunnableConfig, query: str) -> str:
    """Search the documents attached to this project (PDF, DOCX, TXT, MD) and return the most relevant
    passages with their sources. Use for questions about the project, building or specifications."""
    from openscan2bim import rag

    hits = rag.search(_project(config), query)
    if not hits:
        return _result({"error": "No documents are attached to this project."})
    return _result(hits)


ALL_TOOLS = [project_status, run_scan_to_bim, preprocess_point_cloud, segment_point_cloud, reconstruct_building,
             get_model, edit_model_element, export_ifc, quality_check, point_cloud_info, ifc_overview, ifc_find,
             show_in_viewer, list_models, finetune_segmentation, search_documents]
