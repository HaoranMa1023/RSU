"""Learned screenshot structure parser.

The parser predicts a fixed-size set of typed boxes from a screenshot, from which
the target structure graph is built. Training labels are pseudo-labels obtained
by rendering HTML pages in the browser and compressing their DOM into structure
graphs.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from browser_render import render_html_and_collect_dom
from structure_graph import (
    build_structure_graph,
    StructureGraph,
    StructNode,
    BBox,
)

NODE_TYPES = [
    "section", "container", "repeat_group", "card",
    "text_block", "button", "image", "input", "icon_group",
]
NODE_TYPE2IDX = {t: i for i, t in enumerate(NODE_TYPES)}
NUM_NODE_TYPES = len(NODE_TYPES)

VIEWPORT_W = 1440
VIEWPORT_H = 900

DEFAULT_BACKBONE_CKPT = None
DEFAULT_CKPT = os.environ.get(
    "STRUCTURE_PARSER_CKPT", "checkpoints/structure_parser_final.pth"
)

MAX_NODES = 32


def build_pseudo_labels(
    html_path: str,
    png_path: Optional[str] = None,
    viewport: Optional[dict] = None,
) -> list[dict]:
    """Render an HTML file and return its structure nodes as pseudo-labels.

    Each label holds the node type and its bounding box as percentages of the page
    size.
    """
    html_content = Path(html_path).read_text(encoding="utf-8", errors="replace")
    if png_path is not None:
        with Image.open(png_path) as image:
            image_w, image_h = image.size
        if viewport is None:
            viewport = {"width": image_w, "height": min(image_h, VIEWPORT_H)}
    dom_info = render_html_and_collect_dom(html_content, viewport=viewport, html_path=html_path)
    dom_elements = dom_info["elements"]

    if png_path is None:
        with Image.open(io.BytesIO(base64.b64decode(dom_info["screenshot_b64"]))) as image:
            image_w, image_h = image.size
    g = build_structure_graph(dom_elements, viewport_w=image_w)

    labels = []
    for node in g.nodes:
        if node.bbox.w < 5 or node.bbox.h < 5:
            continue
        labels.append({
            "type":  node.node_type,
            "x_pct": node.bbox.x / image_w * 100,
            "y_pct": node.bbox.y / image_h * 100,
            "w_pct": node.bbox.w / image_w * 100,
            "h_pct": node.bbox.h / image_h * 100,
        })
    return labels


def prepare_dataset(
    html_dir: str,
    png_dir: str,
    output_dir: str,
    max_samples: Optional[int] = None,
) -> None:
    """Build pseudo-labels for all ``<name>.html`` / ``<name>.png`` pairs.

    Labels are written to ``<output_dir>/labels`` and an ``index.json`` listing the
    screenshot and label paths is written to ``output_dir``.
    """
    html_dir = Path(html_dir)
    png_dir  = Path(png_dir)
    out_dir  = Path(output_dir)
    label_dir = out_dir / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    html_files = sorted(html_dir.glob("*.html"))
    if max_samples is not None:
        html_files = html_files[:max_samples]

    index = []
    for html_path in html_files:
        stem = html_path.stem
        png_path = png_dir / f"{stem}.png"
        if not png_path.exists():
            continue
        label_path = label_dir / f"{stem}.json"
        if not label_path.exists():
            try:
                labels = build_pseudo_labels(str(html_path), str(png_path))
                label_path.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
            except Exception as exc:
                print(f"[prepare] sample failed: {type(exc).__name__}")
                continue
        index.append({"png": str(png_path), "label": str(label_path)})

    (out_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[prepare] {len(index)} samples written")


_IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _encode_labels(nodes: list[dict], max_nodes: int = MAX_NODES) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert node labels into fixed-size type, box and mask tensors.

    Labels beyond ``max_nodes`` are dropped and unused slots get the extra
    "no object" class.
    """
    types = torch.full((max_nodes,), NUM_NODE_TYPES, dtype=torch.long)
    boxes = torch.zeros(max_nodes, 4, dtype=torch.float32)
    mask  = torch.zeros(max_nodes, dtype=torch.bool)

    for i, n in enumerate(nodes[:max_nodes]):
        types[i] = NODE_TYPE2IDX.get(n["type"], 0)
        boxes[i, 0] = n["x_pct"] / 100.0
        boxes[i, 1] = n["y_pct"] / 100.0
        boxes[i, 2] = n["w_pct"] / 100.0
        boxes[i, 3] = n["h_pct"] / 100.0
        mask[i] = True

    return types, boxes, mask


class StructureParserDataset(Dataset):
    """Screenshot and pseudo-label pairs listed in an ``index.json`` file."""

    def __init__(self, index_path: str, transform=_IMG_TRANSFORM, max_nodes: int = MAX_NODES):
        with open(index_path, encoding="utf-8") as f:
            self.index = json.load(f)
        self.transform = transform
        self.max_nodes = max_nodes

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        entry = self.index[idx]
        img = Image.open(entry["png"]).convert("RGB")
        img_t = self.transform(img)

        with open(entry["label"], encoding="utf-8") as f:
            nodes = json.load(f)

        types_t, boxes_t, mask_t = _encode_labels(nodes, self.max_nodes)
        return {"image": img_t, "types": types_t, "boxes": boxes_t, "mask": mask_t}


BACKBONE_TYPE = "lightweight_patch_2d_v1"


def _load_state(module: nn.Module, state: dict, description: str) -> None:
    """Load a state dict strictly; raise ``ValueError`` on incompatible weights."""
    try:
        module.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError):
        raise ValueError(
            f"Incompatible {description}: expected {BACKBONE_TYPE} weights."
        ) from None


class _LightweightPatchBackbone(nn.Module):
    """Patch-embedding backbone with fixed 2-D sinusoidal position encodings."""

    def __init__(self, ckpt_path: Optional[str] = DEFAULT_BACKBONE_CKPT):
        super().__init__()
        self.out_dim = 256
        self.patch_size = 16
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.out_dim, kernel_size=self.patch_size, stride=self.patch_size),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(self.out_dim)
        self.pretrained_loaded = False
        if ckpt_path is not None:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict):
                raise ValueError("Backbone checkpoint must contain a state_dict.")
            if checkpoint.get("backbone_type", BACKBONE_TYPE) != BACKBONE_TYPE:
                raise ValueError(f"Backbone checkpoint must use {BACKBONE_TYPE}.")
            _load_state(self, checkpoint.get("backbone_state", checkpoint), "backbone checkpoint")
            self.pretrained_loaded = True

    def _positions(self, height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
        """Return sinusoidal position encodings for a ``height`` x ``width`` token grid."""
        quarter = self.out_dim // 4
        frequencies = 10000.0 ** (
            -torch.arange(quarter, device=reference.device, dtype=torch.float32) / quarter
        )
        rows, cols = torch.meshgrid(
            torch.arange(height, device=reference.device, dtype=torch.float32),
            torch.arange(width, device=reference.device, dtype=torch.float32),
            indexing="ij",
        )
        row_angles = rows.reshape(-1, 1) * frequencies
        col_angles = cols.reshape(-1, 1) * frequencies
        return torch.cat(
            (row_angles.sin(), row_angles.cos(), col_angles.sin(), col_angles.cos()), dim=-1
        ).unsqueeze(0).to(dtype=reference.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of RGB images into a sequence of patch tokens."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected RGB images of shape (batch, 3, height, width).")
        if any(size < self.patch_size or size % self.patch_size for size in x.shape[-2:]):
            raise ValueError("Image height and width must be positive multiples of patch size 16.")
        feats = self.stem(x)
        height, width = feats.shape[-2:]
        tokens = feats.flatten(2).transpose(1, 2)
        return self.norm(tokens) + self._positions(height, width, tokens)


class StructureParserModel(nn.Module):
    """Set-prediction parser: learned queries decode patch tokens into typed boxes."""

    def __init__(
        self,
        backbone_ckpt: Optional[str] = DEFAULT_BACKBONE_CKPT,
        max_nodes: int = MAX_NODES,
        d_model: int = 256,
        nhead: int = 8,
        num_decoder_layers: int = 2,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.max_nodes = max_nodes

        self.model_config = {
            "max_nodes": max_nodes,
            "d_model": d_model,
            "nhead": nhead,
            "num_decoder_layers": num_decoder_layers,
        }
        self.backbone = _LightweightPatchBackbone(backbone_ckpt)
        if freeze_backbone and not self.backbone.pretrained_loaded:
            raise ValueError("freeze_backbone=True requires successfully loaded local backbone weights.")
        if freeze_backbone:
            self.backbone.requires_grad_(False)

        self.proj = nn.Linear(self.backbone.out_dim, d_model)
        self.queries = nn.Embedding(max_nodes, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.type_head = nn.Linear(d_model, NUM_NODE_TYPES + 1)
        self.bbox_head = nn.Sequential(nn.Linear(d_model, 4), nn.Sigmoid())

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-query type logits and normalized ``(x, y, w, h)`` boxes."""
        memory = self.proj(self.backbone(images))

        B = images.size(0)
        queries = self.queries.weight.unsqueeze(0).expand(B, -1, -1)
        out = self.decoder(tgt=queries, memory=memory)

        type_logits = self.type_head(out)
        bbox_preds  = self.bbox_head(out)
        return type_logits, bbox_preds


def _loss_fn(
    type_logits: torch.Tensor,
    bbox_preds:  torch.Tensor,
    types_gt:    torch.Tensor,
    boxes_gt:    torch.Tensor,
    mask_gt:     torch.Tensor,
) -> torch.Tensor:
    """Type cross-entropy plus masked L1 box regression loss."""
    B, M, _ = type_logits.shape
    type_loss = nn.functional.cross_entropy(
        type_logits.view(B * M, -1),
        types_gt.view(B * M),
        ignore_index=-1,
    )

    valid = mask_gt.unsqueeze(-1).float()
    bbox_loss = (nn.functional.l1_loss(bbox_preds, boxes_gt, reduction="none") * valid).sum()
    n_valid = valid.sum().clamp(min=1)
    bbox_loss = bbox_loss / n_valid

    return type_loss + bbox_loss


def train_structure_parser(
    index_path: str,
    output_dir: str,
    backbone_ckpt: Optional[str] = DEFAULT_BACKBONE_CKPT,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-4,
    num_workers: int = 4,
    device: str = "cuda",
    freeze_backbone: bool = False,
) -> None:
    """Train the structure parser and save per-epoch and final checkpoints."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = StructureParserDataset(index_path)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=num_workers, pin_memory=True)

    model = StructureParserModel(
        backbone_ckpt=backbone_ckpt, freeze_backbone=freeze_backbone
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            images   = batch["image"].to(device)
            types_gt = batch["types"].to(device)
            boxes_gt = batch["boxes"].to(device)
            mask_gt  = batch["mask"].to(device)

            optimizer.zero_grad()
            type_logits, bbox_preds = model(images)
            loss = _loss_fn(type_logits, bbox_preds, types_gt, boxes_gt, mask_gt)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg = total_loss / max(len(loader), 1)
        print(f"[train] epoch {epoch+1}/{epochs}  loss={avg:.4f}")

        ckpt_path = output_dir / f"epoch_{epoch+1:03d}.pth"
        torch.save({
            "epoch":       epoch + 1,
            "model_state": model.state_dict(),
            "backbone_type": BACKBONE_TYPE,
            "model_config": model.model_config,
            "optimizer":   optimizer.state_dict(),
        }, ckpt_path)

    final_path = output_dir / "structure_parser_final.pth"
    torch.save({
        "model_state": model.state_dict(),
        "backbone_type": BACKBONE_TYPE,
        "model_config": model.model_config,
    }, final_path)
    print("[train] saved final checkpoint")


_CONF_THRESHOLD = 0.5


class StructureParserInference:
    """Load a parser checkpoint and parse screenshots into structure graphs."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_CKPT,
        device: Optional[str] = None,
        conf_threshold: float = _CONF_THRESHOLD,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.conf_threshold = conf_threshold

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("Parser checkpoint must contain a state_dict.")
        if state.get("backbone_type", BACKBONE_TYPE) != BACKBONE_TYPE:
            raise ValueError(f"Parser checkpoint must use {BACKBONE_TYPE}.")
        config = state.get("model_config", {})
        allowed = {"max_nodes", "d_model", "nhead", "num_decoder_layers"}
        if not isinstance(config, dict) or set(config) - allowed:
            raise ValueError("Invalid parser checkpoint model_config.")
        self.model = StructureParserModel(backbone_ckpt=None, **config).to(device)
        _load_state(self.model, state.get("model_state", state), "parser checkpoint")
        self.model.eval()

    def parse(
        self,
        screenshot_path: str,
        viewport_w: Optional[int] = None,
        viewport_h: Optional[int] = None,
    ) -> StructureGraph:
        """Predict the structure nodes of a screenshot and return the populated graph."""
        from structure_graph import populate_graph_relations

        with Image.open(screenshot_path) as source:
            img = source.convert("RGB")
        viewport_w = img.width if viewport_w is None else viewport_w
        viewport_h = img.height if viewport_h is None else viewport_h
        if viewport_w <= 0 or viewport_h <= 0:
            raise ValueError("Target image width and height must be positive.")
        img_t = _IMG_TRANSFORM(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            type_logits, bbox_preds = self.model(img_t)

        probs = type_logits[0].softmax(dim=-1)
        boxes = bbox_preds[0]

        g = StructureGraph()
        for i in range(self.model.max_nodes):
            best_cls = probs[i].argmax().item()
            best_conf = probs[i, best_cls].item()
            if best_cls == NUM_NODE_TYPES or best_conf < self.conf_threshold:
                continue

            x_pct, y_pct, w_pct, h_pct = boxes[i].tolist()
            bbox = BBox(
                x=x_pct * viewport_w,
                y=y_pct * viewport_h,
                w=w_pct * viewport_w,
                h=h_pct * viewport_h,
            )
            node = StructNode(
                node_id=f"xn{i}",
                node_type=NODE_TYPES[best_cls],
                bbox=bbox,
            )
            g.nodes.append(node)

        return populate_graph_relations(g)
