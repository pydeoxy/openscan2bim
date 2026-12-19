"""Open-vocabulary prompts for the vision labeller, mapped to label ids and IFC classes."""

from __future__ import annotations

from dataclasses import dataclass

from openscan2bim.segmentation.labels import ALL_NAME_TO_ID


@dataclass(frozen=True)
class VisionClass:
    label: str  # name in ALL_LABELS
    prompts: tuple[str, ...]  # text phrases given to the detector (any of them votes for this class)
    ifc_class: str
    min_points: int = 30  # smaller 3D clusters are dropped
    dilate_px: int = 0  # grow masks of thin objects so their (sparse) points still fall inside

    @property
    def id(self) -> int:
        return ALL_NAME_TO_ID[self.label]


VOCABULARY: list[VisionClass] = [
    VisionClass("door", ("door",), "IfcDoor", 200),
    VisionClass("window", ("window",), "IfcWindow", 200),
    VisionClass("radiator", ("radiator",), "IfcSpaceHeater", 60),
    VisionClass("light", ("ceiling light", "lamp"), "IfcLightFixture", 20, 1),
    VisionClass("pipe", ("pipe",), "IfcPipeSegment", 40, 3),
    VisionClass("duct", ("ventilation duct",), "IfcDuctSegment", 100),
    VisionClass("air_terminal", ("air vent",), "IfcAirTerminal", 20, 1),
    VisionClass("cable_tray", ("cable tray",), "IfcCableCarrierSegment", 60, 2),
    VisionClass("electrical_panel", ("electrical cabinet",), "IfcElectricDistributionBoard", 60),
    VisionClass("socket_switch", ("light switch", "power socket"), "IfcSwitchingDevice", 5, 2),
    VisionClass("sensor", ("smoke detector",), "IfcSensor", 5, 2),
    VisionClass("fire_equipment", ("fire extinguisher",), "IfcFireSuppressionTerminal", 20),
    VisionClass("tank", ("water tank", "boiler"), "IfcTank", 100),
    VisionClass("sanitary", ("sink", "toilet", "shower"), "IfcSanitaryTerminal", 60),
    VisionClass("table", ("table", "desk"), "IfcFurniture", 150),
    VisionClass("chair", ("chair",), "IfcFurniture", 60),
    VisionClass("sofa", ("sofa", "bed"), "IfcFurniture", 200),
    VisionClass("bookcase", ("bookshelf",), "IfcFurniture", 150),
    VisionClass("cabinet", ("cabinet", "kitchen cabinet"), "IfcFurniture", 150),
    VisionClass("board", ("whiteboard",), "IfcFurniture", 100),
    VisionClass("screen", ("television", "monitor"), "IfcAudioVisualAppliance", 40),
    VisionClass("stair", ("stairs",), "IfcStair", 200),
    VisionClass("railing", ("railing",), "IfcRailing", 60),
]


def prompt_table(vocab: list[VisionClass] = VOCABULARY) -> list[tuple[str, VisionClass]]:
    return [(p, c) for c in vocab for p in c.prompts]
