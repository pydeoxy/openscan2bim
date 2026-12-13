"""BuildingModel -> IFC4 with IfcOpenShell's authoring API.

Geometry is written in the aligned frame; the building placement carries ``to_source`` so the
model sits back on the original scan coordinates. Every element gets a ``Pset_OpenScan2BIM``
with confidence, point support and whether dimensions were measured or assumed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from openscan2bim.scan2bim.reconstruct import BuildingModel

FURNITURE_CLASS = {"table": "TABLE", "chair": "CHAIR", "sofa": "SOFA", "bookcase": "SHELF", "board": "USERDEFINED"}


def _placement(x: float, y: float, z: float, yaw: float = 0.0) -> np.ndarray:
    m = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    m[:3, 3] = [x, y, z]
    return m


def write_ifc(model: BuildingModel, path: str | Path, author: str = "OpenScan2BIM") -> dict:
    import ifcopenshell
    import ifcopenshell.api.aggregate
    import ifcopenshell.api.context
    import ifcopenshell.api.feature
    import ifcopenshell.api.geometry
    import ifcopenshell.api.project
    import ifcopenshell.api.pset
    import ifcopenshell.api.root
    import ifcopenshell.api.spatial
    import ifcopenshell.api.unit

    f = ifcopenshell.api.project.create_file(version="IFC4")
    project = ifcopenshell.api.root.create_entity(f, ifc_class="IfcProject", name=model.name)
    ifcopenshell.api.unit.assign_unit(f)  # metres, SI
    model3d = ifcopenshell.api.context.add_context(f, context_type="Model")
    body = ifcopenshell.api.context.add_context(f, context_type="Model", context_identifier="Body",
                                                target_view="MODEL_VIEW", parent=model3d)

    site = ifcopenshell.api.root.create_entity(f, ifc_class="IfcSite", name="Site")
    building = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuilding", name=model.name)
    ifcopenshell.api.aggregate.assign_object(f, products=[site], relating_object=project)
    ifcopenshell.api.aggregate.assign_object(f, products=[building], relating_object=site)
    to_source = np.array(model.to_source) if model.to_source else np.eye(4)
    ifcopenshell.api.geometry.edit_object_placement(f, product=site, matrix=np.eye(4))
    ifcopenshell.api.geometry.edit_object_placement(f, product=building, matrix=to_source)

    def pset(element, **props):
        ps = ifcopenshell.api.pset.add_pset(f, product=element, name="Pset_OpenScan2BIM")
        ifcopenshell.api.pset.edit_pset(f, pset=ps, properties={k: v for k, v in props.items() if v is not None})

    def place(element, matrix, parent):
        # Matrices are expressed in the building frame; IfcOpenShell expects absolute placements.
        absolute = to_source @ matrix
        ifcopenshell.api.geometry.edit_object_placement(f, product=element, matrix=absolute)

    def box_rep(length, width, height):
        # A centred box: wall profile is length x thickness, extruded by height.
        return ifcopenshell.api.geometry.add_wall_representation(
            f, context=body, length=length, height=height, thickness=width, offset=-width / 2)

    counts: dict[str, int] = {}
    storeys = {}
    contained: dict[str, list] = {}
    for st in model.storeys:
        e = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuildingStorey", name=st.name)
        e.Elevation = st.elevation
        ifcopenshell.api.aggregate.assign_object(f, products=[e], relating_object=building)
        place(e, _placement(0, 0, st.elevation), building)
        storeys[st.id] = e
        contained[st.id] = []

    walls = {}
    for w in model.walls:
        st = next(s for s in model.storeys if s.id == w.storey)
        e = ifcopenshell.api.root.create_entity(f, ifc_class="IfcWall", predefined_type="SOLIDWALL", name=w.id)
        yaw = math.atan2(w.end[1] - w.start[1], w.end[0] - w.start[0])
        rep = box_rep(w.length, w.thickness, w.height)
        ifcopenshell.api.geometry.assign_representation(f, product=e, representation=rep)
        place(e, _placement(w.start[0], w.start[1], w.base, yaw), storeys[w.storey])
        pset(e, Confidence=w.confidence, PointCount=w.point_count, ThicknessMeasured=w.thickness_measured,
             Length=round(w.length, 3), Thickness=w.thickness, Height=w.height)
        contained[st.id].append(e)
        walls[w.id] = (e, w, yaw)
    counts["IfcWall"] = len(walls)

    for o in model.openings:
        if o.wall not in walls:
            continue
        wall_e, w, yaw = walls[o.wall]
        d = np.subtract(w.end, w.start) / max(w.length, 1e-9)
        origin = np.array(w.start) + d * o.offset
        opening = ifcopenshell.api.root.create_entity(f, ifc_class="IfcOpeningElement", name=f"{o.id}-void")
        rep = box_rep(o.width, w.thickness + 0.1, o.height)
        ifcopenshell.api.geometry.assign_representation(f, product=opening, representation=rep)
        place(opening, _placement(origin[0], origin[1], w.base + o.sill, yaw), wall_e)
        ifcopenshell.api.feature.add_feature(f, feature=opening, element=wall_e)

        cls = "IfcDoor" if o.kind == "door" else "IfcWindow"
        fill = ifcopenshell.api.root.create_entity(f, ifc_class=cls, name=o.id)
        fill.OverallWidth, fill.OverallHeight = o.width, o.height
        rep = box_rep(o.width, 0.05, o.height)
        ifcopenshell.api.geometry.assign_representation(f, product=fill, representation=rep)
        place(fill, _placement(origin[0], origin[1], w.base + o.sill, yaw), wall_e)
        ifcopenshell.api.feature.add_filling(f, opening=opening, element=fill)
        pset(fill, Confidence=o.confidence, DetectedFrom=o.source)
        contained[w.storey].append(fill)
        counts[cls] = counts.get(cls, 0) + 1

    for s in model.slabs:
        st = next(x for x in model.storeys if x.id == s.storey)
        poly = [tuple(p) for p in s.polygon]
        if s.kind == "floor":
            e = ifcopenshell.api.root.create_entity(f, ifc_class="IfcSlab", predefined_type="FLOOR", name=s.id)
            z = s.z - s.thickness
            cls = "IfcSlab"
        else:
            e = ifcopenshell.api.root.create_entity(f, ifc_class="IfcCovering", predefined_type="CEILING", name=s.id)
            z = s.z
            cls = "IfcCovering"
        rep = ifcopenshell.api.geometry.add_slab_representation(f, context=body, depth=s.thickness, polyline=poly)
        ifcopenshell.api.geometry.assign_representation(f, product=e, representation=rep)
        place(e, _placement(0, 0, z), storeys[st.id])
        pset(e, Confidence=s.confidence, Role=s.role)
        contained[st.id].append(e)
        counts[cls] = counts.get(cls, 0) + 1

        if s.kind == "floor" and s.role == "main":
            space =ifcopenshell.api.root.create_entity(f, ifc_class="IfcSpace", name=f"Space {st.name}")
            rep = ifcopenshell.api.geometry.add_slab_representation(f, context=body, depth=st.height, polyline=poly)
            ifcopenshell.api.geometry.assign_representation(f, product=space, representation=rep)
            ifcopenshell.api.aggregate.assign_object(f, products=[space], relating_object=storeys[st.id])
            place(space, _placement(0, 0, st.elevation), storeys[st.id])
            counts["IfcSpace"] = counts.get("IfcSpace", 0) + 1

    for el in model.elements:
        if el.kind == "column":
            e = ifcopenshell.api.root.create_entity(f, ifc_class="IfcColumn", predefined_type="COLUMN", name=el.id)
        elif el.kind == "beam":
            e = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBeam", predefined_type="BEAM", name=el.id)
        else:
            e = ifcopenshell.api.root.create_entity(
                f, ifc_class="IfcFurniture", predefined_type=FURNITURE_CLASS.get(el.kind, "USERDEFINED"), name=el.id)
            if FURNITURE_CLASS.get(el.kind) == "USERDEFINED":
                e.ObjectType = el.kind
        length, width, height = el.size
        rep = box_rep(length, width, height)
        ifcopenshell.api.geometry.assign_representation(f, product=e, representation=rep)
        # Box origin is the middle of one short end at the bottom; shift from the centre.
        c, s_ = math.cos(el.yaw), math.sin(el.yaw)
        x0 = el.center[0] - c * length / 2
        y0 = el.center[1] - s_ * length / 2
        place(e, _placement(x0, y0, el.center[2] - height / 2, el.yaw), storeys[el.storey])
        pset(e, Confidence=el.confidence, PointCount=el.point_count, DetectedClass=el.kind)
        contained[el.storey].append(e)
        counts[e.is_a()] = counts.get(e.is_a(), 0) + 1

    for sid, products in contained.items():
        if products:
            ifcopenshell.api.spatial.assign_container(f, products=products, relating_structure=storeys[sid])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f.write(str(path))
    return {"path": str(path), "counts": counts, "schema": "IFC4"}
