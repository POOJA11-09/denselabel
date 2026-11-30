/**
 * The annotation canvas (Konva). Renders the image and annotations and implements all drawing
 * interactions in image pixel coordinates. Persistence is done by the parent through callbacks.
 */
import { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { Circle, Group, Image as KImage, Layer, Line, Rect, Stage } from "react-konva";
import type Konva from "konva";
import { api } from "../lib/api";
import type { Annotation, ImageInfo, Label, Tool } from "../lib/types";
import { clampToImage, flatToPoints, hexToRgba, nearestEdge, type Pt, pointsToFlat } from "../lib/geometry";

export type SamPoint = { x: number; y: number; positive: boolean };
export type SamState = { points: SamPoint[]; box: number[] | null; preview: number[][] | null; targetId: number | null };

export interface CanvasHandle {
  fit: () => void;
  focusOn: (a: Annotation) => void;
  closePolygon: () => void;
  removeLastPoint: () => boolean;
  cancelDrawing: () => void;
}

interface Props {
  image: ImageInfo;
  labels: Label[];
  annotations: Annotation[];
  selectedId: number | null;
  tool: Tool;
  activeLabel: Label;
  sam: SamState;
  brushSize: number;
  onSelect: (id: number | null) => void;
  /** A counted annotation gesture (polygon point, box, SAM click, brush stroke, select, vertex edit). */
  onAction: (name: string) => void;
  /** Zoom / pan: activity, but not an annotation interaction. */
  onView: (name: string) => void;
  onSam: (s: { points: SamPoint[]; box: number[] | null }) => void;
  onCreatePolygon: (flat: number[]) => void;
  onCreateBox: (bbox: number[]) => void;
  onEditGeometry: (a: Annotation, seg: number[][]) => void;
  onBrush: (pngDataUrl: string, target: Annotation | null) => void;
}

function useHtmlImage(src: string) {
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  useEffect(() => {
    const el = new window.Image();
    el.onload = () => setImg(el);
    el.src = src;
    return () => {
      el.onload = null;
    };
  }, [src]);
  return img;
}

const AnnotationCanvas = forwardRef<CanvasHandle, Props>(function AnnotationCanvas(props, ref) {
  const { image, labels, annotations, selectedId, tool, activeLabel, sam, brushSize } = props;
  const wrap = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const brushNode = useRef<Konva.Image>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 });
  const [draft, setDraft] = useState<Pt[]>([]); // polygon in progress
  const [cursor, setCursor] = useState<Pt | null>(null);
  const [dragBox, setDragBox] = useState<{ a: Pt; b: Pt } | null>(null);
  const [editing, setEditing] = useState<{ id: number; seg: number[][] } | null>(null);
  const [space, setSpace] = useState(false);
  const [, setBrushTick] = useState(0); // re-render when a brush stroke starts
  const panning = useRef<{ sx: number; sy: number; vx: number; vy: number } | null>(null);
  const brush = useRef<{ canvas: HTMLCanvasElement; target: Annotation | null; drawing: boolean; erase: boolean; last: Pt | null } | null>(null);
  const htmlImg = useHtmlImage(api.imageUrl(image.id));
  const colors = useMemo(() => Object.fromEntries(labels.map((l) => [l.id, l.color])), [labels]);

  // ---- sizing & view -------------------------------------------------------------------------------
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fit = useCallback(() => {
    const s = Math.min(size.w / image.width, size.h / image.height) * 0.96;
    setView({ scale: s, x: (size.w - image.width * s) / 2, y: (size.h - image.height * s) / 2 });
  }, [size, image.width, image.height]);
  useEffect(() => { fit(); }, [fit, image.id]);

  const toImage = useCallback((): Pt | null => {
    const p = stageRef.current?.getPointerPosition();
    if (!p) return null;
    return { x: (p.x - view.x) / view.scale, y: (p.y - view.y) / view.scale };
  }, [view]);

  useEffect(() => {
    const down = (e: KeyboardEvent) => { if (e.code === "Space" && (e.target as HTMLElement).tagName !== "INPUT") setSpace(true); };
    const up = (e: KeyboardEvent) => { if (e.code === "Space") setSpace(false); };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, []);

  useEffect(() => { setDraft([]); setDragBox(null); setEditing(null); brush.current = null; }, [tool, image.id]);
  useEffect(() => { setEditing(null); }, [selectedId]);

  // ---- imperative API ----------------------------------------------------------------------------------
  const closePolygon = useCallback(() => {
    if (draft.length >= 3) props.onCreatePolygon(pointsToFlat(draft));
    setDraft([]);
  }, [draft, props]);

  useImperativeHandle(ref, () => ({
    fit,
    focusOn: (a) => {
      const [x, y, w, h] = a.bbox;
      const visibleW = size.w / view.scale, visibleH = size.h / view.scale;
      const cx = x + w / 2, cy = y + h / 2;
      // only pan if the object is outside the current view, keep the zoom level
      const left = -view.x / view.scale, top = -view.y / view.scale;
      if (cx < left || cx > left + visibleW || cy < top || cy > top + visibleH) {
        setView((v) => ({ ...v, x: size.w / 2 - cx * v.scale, y: size.h / 2 - cy * v.scale }));
      }
    },
    closePolygon,
    removeLastPoint: () => {
      if (!draft.length) return false;
      setDraft((d) => d.slice(0, -1));
      return true;
    },
    cancelDrawing: () => { setDraft([]); setDragBox(null); setEditing(null); },
  }), [fit, size, view, closePolygon, draft.length]);

  // ---- brush ---------------------------------------------------------------------------------------
  const startBrush = (p: Pt, erase: boolean) => {
    const target = annotations.find((a) => a.id === selectedId) ?? null;
    let b = brush.current;
    if (!b || b.target?.id !== target?.id) {
      const c = document.createElement("canvas");
      c.width = image.width;
      c.height = image.height;
      const ctx = c.getContext("2d")!;
      ctx.fillStyle = hexToRgba(colors[target?.label_id ?? activeLabel.id] ?? "#ff0000", 1);
      if (target) {
        for (const poly of target.segmentation) {
          const pts = flatToPoints(poly);
          ctx.beginPath();
          pts.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
          ctx.closePath();
          ctx.fill();
        }
      }
      b = { canvas: c, target, drawing: false, erase, last: null };
      brush.current = b;
    }
    b.drawing = true;
    b.erase = erase;
    b.last = null;
    setBrushTick((t) => t + 1);
    props.onAction(erase ? "brush_erase" : "brush_stroke");
    paint(p);
  };

  const paint = (p: Pt) => {
    const b = brush.current;
    if (!b?.drawing) return;
    const ctx = b.canvas.getContext("2d")!;
    ctx.globalCompositeOperation = b.erase ? "destination-out" : "source-over";
    ctx.strokeStyle = ctx.fillStyle = hexToRgba(colors[b.target?.label_id ?? activeLabel.id] ?? "#ff0000", 1);
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.beginPath();
    if (b.last) {
      ctx.moveTo(b.last.x, b.last.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
    } else {
      ctx.arc(p.x, p.y, brushSize / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    b.last = p;
    brushNode.current?.getLayer()?.batchDraw();
  };

  const endBrush = () => {
    const b = brush.current;
    if (!b?.drawing) return;
    b.drawing = false;
    props.onBrush(b.canvas.toDataURL("image/png"), b.target);
    brush.current = null; // the saved annotation becomes the next target via selection
  };

  // ---- pointer handlers ----------------------------------------------------------------------------
  const onDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const evt = e.evt;
    if (evt.button === 1 || space || tool === "pan") {
      panning.current = { sx: evt.clientX, sy: evt.clientY, vx: view.x, vy: view.y };
      props.onView("pan");
      return;
    }
    if (evt.button !== 0) return;
    const p = toImage();
    if (!p) return;
    const q = clampToImage(p, image.width, image.height);
    if (tool === "box" || tool === "sam") setDragBox({ a: q, b: q });
    if (tool === "brush") startBrush(q, evt.shiftKey);
    if (tool === "select" && e.target === e.target.getStage()) props.onSelect(null);
    if (tool === "select" && e.target.getClassName() === "Image" && e.target !== brushNode.current) props.onSelect(null);
  };

  const onMove = () => {
    const p = toImage();
    setCursor(p);
    if (panning.current || !p) return; // panning is tracked on window
    const q = clampToImage(p, image.width, image.height);
    if (dragBox) setDragBox({ a: dragBox.a, b: q });
    if (tool === "brush") paint(q);
  };

  const onUp = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (panning.current) {
      panning.current = null;
      return;
    }
    const p = toImage();
    if (!p) return;
    const q = clampToImage(p, image.width, image.height);
    if (tool === "brush") return endBrush();
    if (dragBox) {
      const x0 = Math.min(dragBox.a.x, q.x), y0 = Math.min(dragBox.a.y, q.y);
      const w = Math.abs(q.x - dragBox.a.x), h = Math.abs(q.y - dragBox.a.y);
      setDragBox(null);
      const isDrag = w * view.scale > 4 && h * view.scale > 4;
      if (tool === "box" && isDrag) {
        props.onAction("box");
        return props.onCreateBox([x0, y0, w, h]);
      }
      if (tool === "sam") {
        if (isDrag) {
          props.onAction("sam_box");
          return props.onSam({ points: sam.points, box: [x0, y0, x0 + w, y0 + h] });
        }
        props.onAction(e.evt.shiftKey ? "sam_click_negative" : "sam_click");
        return props.onSam({ points: [...sam.points, { x: q.x, y: q.y, positive: !e.evt.shiftKey }], box: sam.box });
      }
      return;
    }
    if (tool === "polygon") {
      if (draft.length >= 3 && Math.hypot(draft[0].x - q.x, draft[0].y - q.y) * view.scale < 10) {
        props.onAction("polygon_close");
        return closePolygon();
      }
      props.onAction("polygon_point");
      setDraft((d) => [...d, q]);
    }
  };

  // window-level pan tracking so the drag continues outside the stage
  useEffect(() => {
    const move = (e: MouseEvent) => {
      const pn = panning.current;
      if (!pn) return;
      setView((v) => ({ ...v, x: pn.vx + e.clientX - pn.sx, y: pn.vy + e.clientY - pn.sy }));
    };
    const up = () => { panning.current = null; };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    return () => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); };
  }, []);

  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    const p = stageRef.current?.getPointerPosition();
    if (!p) return;
    props.onView("zoom");
    const factor = e.evt.deltaY < 0 ? 1.15 : 1 / 1.15;
    setView((v) => {
      const s = Math.max(0.05, Math.min(40, v.scale * factor));
      const ix = (p.x - v.x) / v.scale, iy = (p.y - v.y) / v.scale;
      return { scale: s, x: p.x - ix * s, y: p.y - iy * s };
    });
  };

  // ---- vertex editing ------------------------------------------------------------------------------
  const selected = annotations.find((a) => a.id === selectedId) ?? null;
  const editSeg = editing && selected && editing.id === selected.id ? editing.seg : selected?.segmentation;

  const moveVertex = (part: number, idx: number, pos: Pt, commit: boolean) => {
    if (!selected) return;
    const base = (editing && editing.id === selected.id ? editing.seg : selected.segmentation).map((p) => [...p]);
    const q = clampToImage(pos, image.width, image.height);
    base[part][idx * 2] = Math.round(q.x * 100) / 100;
    base[part][idx * 2 + 1] = Math.round(q.y * 100) / 100;
    setEditing({ id: selected.id, seg: base });
    if (commit) {
      props.onAction("vertex_move");
      props.onEditGeometry(selected, base);
    }
  };

  const removeVertex = (part: number, idx: number) => {
    if (!selected || selected.segmentation[part].length <= 6) return;
    const base = selected.segmentation.map((p) => [...p]);
    base[part].splice(idx * 2, 2);
    props.onAction("vertex_delete");
    props.onEditGeometry(selected, base);
  };

  const insertVertex = (a: Annotation) => {
    const p = toImage();
    if (!p || a.id !== selectedId) return;
    let best = { part: 0, index: 0, d: Infinity };
    a.segmentation.forEach((poly, part) => {
      const r = nearestEdge(poly, p);
      if (r.d < best.d) best = { part, ...r };
    });
    const base = a.segmentation.map((x) => [...x]);
    base[best.part].splice((best.index + 1) * 2, 0, Math.round(p.x * 100) / 100, Math.round(p.y * 100) / 100);
    props.onAction("vertex_insert");
    props.onEditGeometry(a, base);
  };

  // ---- render --------------------------------------------------------------------------------------
  const s = view.scale;
  const cursorStyle = space || tool === "pan" ? "grab" : tool === "select" ? "default" : "crosshair";
  const ordered = [...annotations].sort((a, b) => (a.id === selectedId ? 1 : 0) - (b.id === selectedId ? 1 : 0));

  return (
    <div ref={wrap} style={{ position: "absolute", inset: 0, cursor: cursorStyle }} onContextMenu={(e) => e.preventDefault()}>
      <Stage ref={stageRef} width={size.w} height={size.h} onMouseDown={onDown} onMouseMove={onMove} onMouseUp={onUp} onWheel={onWheel}>
        <Layer>
          <Group x={view.x} y={view.y} scaleX={s} scaleY={s}>
            {htmlImg && <KImage image={htmlImg} width={image.width} height={image.height} />}
            {ordered.map((a) => {
              const color = colors[a.label_id] ?? "#ff0000";
              const pending = a.status === "pending";
              const isSel = a.id === selectedId;
              const seg = isSel && editSeg ? editSeg : a.segmentation;
              return seg.map((poly, i) => (
                <Line
                  key={`${a.id}-${i}`}
                  points={poly}
                  closed
                  perfectDrawEnabled={false}
                  stroke={pending ? "#ffd166" : color}
                  strokeWidth={(isSel ? 3 : 1.5) / s}
                  dash={pending ? [6 / s, 4 / s] : undefined}
                  fill={hexToRgba(color, isSel ? 0.35 : pending ? 0.12 : 0.25)}
                  listening={tool === "select"}
                  onClick={(e) => {
                    e.cancelBubble = true;
                    if (a.id !== selectedId) props.onAction("select");
                    props.onSelect(a.id);
                  }}
                  onDblClick={() => tool === "select" && insertVertex(a)}
                />
              ));
            })}
            {/* vertex handles of the selected annotation */}
            {tool === "select" && selected && editSeg &&
              editSeg.map((poly, part) =>
                flatToPoints(poly).map((pt, idx) => (
                  <Circle
                    key={`h-${part}-${idx}`}
                    x={pt.x}
                    y={pt.y}
                    radius={4 / s}
                    fill="#ffffff"
                    stroke="#1d2320"
                    strokeWidth={1 / s}
                    draggable
                    onMouseDown={(e) => { e.cancelBubble = true; }}
                    onClick={(e) => { e.cancelBubble = true; if (e.evt.altKey) removeVertex(part, idx); }}
                    onDragMove={(e) => moveVertex(part, idx, { x: e.target.x(), y: e.target.y() }, false)}
                    onDragEnd={(e) => moveVertex(part, idx, { x: e.target.x(), y: e.target.y() }, true)}
                  />
                )),
              )}
            {/* polygon in progress */}
            {draft.length > 0 && (
              <>
                <Line points={pointsToFlat(cursor ? [...draft, cursor] : draft)} stroke={activeLabel.color} strokeWidth={2 / s} dash={[4 / s, 3 / s]} listening={false} />
                {draft.map((p, i) => <Circle key={i} x={p.x} y={p.y} radius={(i === 0 ? 5 : 3) / s} fill={i === 0 ? "#ffffff" : activeLabel.color} stroke={activeLabel.color} strokeWidth={1 / s} listening={false} />)}
              </>
            )}
            {/* box drag */}
            {dragBox && (
              <Rect
                x={Math.min(dragBox.a.x, dragBox.b.x)} y={Math.min(dragBox.a.y, dragBox.b.y)}
                width={Math.abs(dragBox.b.x - dragBox.a.x)} height={Math.abs(dragBox.b.y - dragBox.a.y)}
                stroke={tool === "sam" ? "#ffffff" : activeLabel.color} strokeWidth={1.5 / s} dash={[5 / s, 4 / s]} listening={false}
              />
            )}
            {/* SAM prompts and preview */}
            {sam.box && <Rect x={sam.box[0]} y={sam.box[1]} width={sam.box[2] - sam.box[0]} height={sam.box[3] - sam.box[1]} stroke="#ffffff" strokeWidth={1.5 / s} listening={false} />}
            {sam.preview?.map((poly, i) => <Line key={`pv${i}`} points={poly} closed stroke="#ffffff" strokeWidth={2 / s} dash={[5 / s, 3 / s]} fill="rgba(255,255,255,0.25)" listening={false} />)}
            {sam.points.map((p, i) => (
              <Circle key={`sp${i}`} x={p.x} y={p.y} radius={5 / s} fill={p.positive ? "#2ecc71" : "#e74c3c"} stroke="#ffffff" strokeWidth={1.5 / s} listening={false} />
            ))}
            {/* brush overlay and cursor */}
            {tool === "brush" && brush.current && <KImage ref={brushNode} image={brush.current.canvas} opacity={0.5} listening={false} />}
            {tool === "brush" && cursor && <Circle x={cursor.x} y={cursor.y} radius={brushSize / 2} stroke="#ffffff" strokeWidth={1 / s} listening={false} />}
          </Group>
        </Layer>
      </Stage>
    </div>
  );
});

export default AnnotationCanvas;
