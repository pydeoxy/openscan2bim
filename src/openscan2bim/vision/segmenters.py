"""2D open-vocabulary instance segmentation: a text-prompted box detector followed by SAM 2.1 masks.

Backends (Hugging Face transformers, Apache-2.0 weights, downloaded on first use):
  owlv2           OWLv2 large: encodes the image once and scores every prompt independently, so a long
                  vocabulary costs little and does not dilute recall. Default.
  grounding-dino  Grounding DINO base: sharper boxes, but recall drops when many classes share one prompt,
                  so prompts are run in small groups (slower).
SAM 3 (text -> masks in one model) fits the same interface once its gated weights are accessible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from openscan2bim.vision.vocab import VOCABULARY, VisionClass, prompt_table

SAM_MODEL = "facebook/sam2.1-hiera-large"
DETECTORS = {
    "owlv2": "google/owlv2-large-patch14-ensemble",
    "grounding-dino": "IDEA-Research/grounding-dino-base",
}


@dataclass
class Mask2D:
    cls: VisionClass
    prompt: str
    score: float  # detector score x SAM mask quality
    box: tuple[float, float, float, float]
    mask: np.ndarray  # (H, W) bool


class PromptSegmenter:
    """Text prompts -> instance masks on one RGB image."""

    def __init__(self, detector: str = "owlv2", vocab: list[VisionClass] = VOCABULARY, device: str | None = None,
                 box_threshold: float | None = None, max_box_fraction: float = 0.6):
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            Owlv2ForObjectDetection,
            Owlv2Processor,
            Sam2Model,
            Sam2Processor,
        )

        if detector not in DETECTORS:
            raise ValueError(f"Unknown detector {detector!r}; choose from {sorted(DETECTORS)}")
        self.kind = detector
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.table = prompt_table(vocab)
        self.max_box_fraction = max_box_fraction
        mid = DETECTORS[detector]
        if detector == "owlv2":
            self.proc = Owlv2Processor.from_pretrained(mid)
            self.det = Owlv2ForObjectDetection.from_pretrained(mid)
            self.threshold = box_threshold or 0.18
        else:
            self.proc = AutoProcessor.from_pretrained(mid)
            self.det = AutoModelForZeroShotObjectDetection.from_pretrained(mid)
            self.threshold = box_threshold or 0.3
        self.det = self.det.to(self.dev).eval()
        self.sam_proc = Sam2Processor.from_pretrained(SAM_MODEL)
        self.sam = Sam2Model.from_pretrained(SAM_MODEL).to(self.dev).eval()

    # ---- detection ----------------------------------------------------------------------------------
    @torch.inference_mode()
    def _detect_owl(self, img: Image.Image):
        texts = [[f"a photo of a {p}" for p, _ in self.table]]
        inp = self.proc(text=texts, images=img, return_tensors="pt").to(self.dev)
        out = self.det(**inp)
        # OWLv2 pads to a square; our faces are square, so target size = image size
        res = self.proc.post_process_grounded_object_detection(out, threshold=self.threshold,
                                                               target_sizes=[img.size[::-1]])[0]
        return [(b, float(s), int(k)) for b, s, k in zip(res["boxes"].tolist(), res["scores"], res["labels"])]

    @torch.inference_mode()
    def _detect_dino(self, img: Image.Image, group: int = 4):
        prompts = [p for p, _ in self.table]
        found = []
        for i in range(0, len(prompts), group):
            chunk = prompts[i:i + group]
            inp = self.proc(images=img, text=[chunk], return_tensors="pt").to(self.dev)
            out = self.det(**inp)
            res = self.proc.post_process_grounded_object_detection(
                out, inp.input_ids, threshold=self.threshold, text_threshold=0.25, target_sizes=[img.size[::-1]])[0]
            for b, s, t in zip(res["boxes"].tolist(), res["scores"].tolist(), res["text_labels"]):
                if t in chunk:
                    found.append((b, float(s), i + chunk.index(t)))
        return found

    # ---- masks ---------------------------------------------------------------------------------------
    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> list[Mask2D]:
        img = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
        w, h = img.size
        dets = self._detect_owl(img) if self.kind == "owlv2" else self._detect_dino(img)
        dets = [d for d in dets
                if (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]) <= self.max_box_fraction * w * h]
        if not dets:
            return []
        out: list[Mask2D] = []
        for i in range(0, len(dets), 32):
            chunk = dets[i:i + 32]
            inp = self.sam_proc(images=img, input_boxes=[[d[0] for d in chunk]], return_tensors="pt").to(self.dev)
            pred = self.sam(**inp, multimask_output=False)
            masks = self.sam_proc.post_process_masks(pred.pred_masks.cpu(), inp["original_sizes"])[0][:, 0]
            iou = pred.iou_scores.float().cpu().reshape(-1).numpy()
            for (box, score, k), m, q in zip(chunk, masks.numpy(), iou):
                if m.sum() < 4:
                    continue
                prompt, cls = self.table[k]
                out.append(Mask2D(cls, prompt, score * float(q), tuple(box), m.astype(bool)))
        return out
