import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, ApiError } from "../lib/api";
import { History } from "../lib/history";
import { type ActionKind, SessionLogger } from "../lib/telemetry";
import type { Annotation, ImageInfo, ModelStatus, Neighbors, Project, StudyMode, Tool } from "../lib/types";
import { errText, useToast } from "../components/Toast";
import AnnotationCanvas, { type CanvasHandle, type SamState } from "../components/AnnotationCanvas";
import ReviewPanel from "../components/ReviewPanel";

/** Confidence thresholds are model specific (THRESHOLD_SAM3 / THRESHOLD_PROJECT in .env, chosen
 * on the validation split by eval/threshold_sweep.py). Every image starts with the threshold of the
 * model in use, so all study participants see the same proposals; moving the slider is logged. */

const TOOLS: { id: Tool; icon: string; key: string; title: string; ai?: boolean }[] = [
  { id: "select", icon: "↖", key: "V", title: "Select / edit vertices (double-click edge = add point, Alt+click point = remove)" },
  { id: "sam", icon: "✦", key: "S", title: "AI click: left = add, Shift+click = remove, drag = box, Enter = save", ai: true },
  { id: "polygon", icon: "⬠", key: "P", title: "Polygon: click points, Enter or click first point to close" },
  { id: "box", icon: "▭", key: "B", title: "Bounding box: drag" },
  { id: "brush", icon: "●", key: "R", title: "Brush: paint a mask, Shift = erase, [ ] = size" },
  { id: "pan", icon: "✋", key: "H", title: "Pan (or hold Space / middle mouse)" },
];

export default function EditorPage() {
  const imageId = Number(useParams().imageId);
  const nav = useNavigate();
  const toast = useToast();
  const canvas = useRef<CanvasHandle>(null);

  const [image, setImage] = useState<ImageInfo | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [anns, setAnns] = useState<Annotation[]>([]);
  const [neighbors, setNeighbors] = useState<Neighbors | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [labelId, setLabelId] = useState<number | null>(null);
  const [tool, setTool] = useState<Tool>("select");
  const [threshold, setThreshold] = useState(0.4);
  const [thresholdTouched, setThresholdTouched] = useState(false);
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [loggingOk, setLoggingOk] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [lastLatency, setLastLatency] = useState<string>("");
  const [brushSize, setBrushSize] = useState(12);
  const [sam, setSam] = useState<SamState>({ points: [], box: null, preview: null, targetId: null });
  const [participant, setParticipant] = useState(() => localStorage.getItem("dl_participant") ?? "");
  const [mode, setMode] = useState<StudyMode>(() => (localStorage.getItem("dl_mode") as StudyMode) || "assisted");
  const [model, setModel] = useState<string>("");
  // 1-click mode: in the AI click tool every plain click (or box) on a new object saves it at once
  const [oneClick, setOneClick] = useState(() => localStorage.getItem("dl_oneclick") !== "0");
  const [, force] = useState(0);
  const history = useMemo(() => new History(() => force((n) => n + 1)), []);
  const logger = useRef<SessionLogger | null>(null);
  const thresholdTimer = useRef<number | null>(null);
  const order = localStorage.getItem("dl_order") ?? "id";
  const assisted = mode === "assisted";

  const log = useCallback((type: string, payload: Record<string, unknown> = {}) => logger.current?.log(type, payload), []);
  /** a counted interaction (canvas gesture, button/control, keyboard shortcut) */
  const act = useCallback((kind: ActionKind, name: string, payload: Record<string, unknown> = {}) => logger.current?.action(kind, name, payload), []);
  const showToast = toast.show; // stable (useCallback inside useToast)
  const fail = useCallback((e: unknown) => showToast(errText(e), true), [showToast]);
  const upsert = useCallback((a: Annotation) => setAnns((xs) => (xs.some((x) => x.id === a.id) ? xs.map((x) => (x.id === a.id ? a : x)) : [...xs, a])), []);
  const drop = useCallback((id: number) => setAnns((xs) => xs.filter((x) => x.id !== id)), []);

  // ---- loading & session lifecycle ---------------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    setSelected(null);
    setSam({ points: [], box: null, preview: null, targetId: null });
    history.clear();
    (async () => {
      try {
        const img = await api.image(imageId);
        const [p, a, nb] = await Promise.all([api.project(img.project_id), api.annotations(imageId), api.neighbors(imageId, order)]);
        if (cancelled) return;
        setImage(img);
        setProject(p);
        setAnns(a);
        setNeighbors(nb);
        setLabelId((cur) => (cur && p.labels.some((l) => l.id === cur) ? cur : p.labels[0]?.id ?? null));
      } catch (e) {
        fail(e);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [imageId, order, history, fail]);

  const acceptedCount = anns.filter((a) => a.status === "accepted").length;
  const acceptedRef = useRef(0);
  acceptedRef.current = acceptedCount;

  useEffect(() => {
    if (!image) return;
    const lg = new SessionLogger(image.id, participant, mode);
    lg.onHealth = setLoggingOk;
    logger.current = lg;
    configLogged.current = false;
    if (mode === "assisted") api.prepare(image.id).catch(() => undefined); // warm SAM embedding
    const onUnload = () => lg.beacon(acceptedRef.current);
    window.addEventListener("beforeunload", onUnload);
    return () => {
      window.removeEventListener("beforeunload", onUnload);
      lg.end(acceptedRef.current);
    };
    // participant changes are saved but do not restart the session
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image?.id, mode]);

  useEffect(() => {
    localStorage.setItem("dl_participant", participant);
    if (logger.current) logger.current.participant = participant;
  }, [participant]);
  useEffect(() => localStorage.setItem("dl_mode", mode), [mode]);
  useEffect(() => localStorage.setItem("dl_oneclick", oneClick ? "1" : "0"), [oneClick]);
  // study mode: the click mode is fixed by the server (STUDY_ONE_CLICK) and cannot be changed
  const oneClickLocked = !!status?.study_mode;
  useEffect(() => {
    if (status?.study_mode && typeof status.study_one_click === "boolean") setOneClick(status.study_one_click);
  }, [status]);
  useEffect(() => {
    api.aiStatus().then(setStatus).catch(() => undefined);
  }, []);
  // every image starts with the default threshold of the model in use
  useEffect(() => setThresholdTouched(false), [image?.id, model]);
  useEffect(() => {
    if (!assisted && tool === "sam") setTool("select");
  }, [assisted, tool]);

  // ---- study configuration (which model and threshold this session uses) -------------------------
  const effectiveModel = useMemo(() => {
    if (!assisted) return "none";
    const choice = model || project?.suggest_model || "auto";
    if (choice !== "auto") return choice;
    if (status?.models?.sam3?.enabled) return "sam3";
    return project?.active_model_version_id ? "maskrcnn_project" : "maskrcnn_coco";
  }, [assisted, model, project, status]);
  const modelDefaultThreshold = status?.thresholds?.[effectiveModel] ?? status?.default_threshold ?? 0.4;
  useEffect(() => {
    if (!thresholdTouched) setThreshold(modelDefaultThreshold);
  }, [modelDefaultThreshold, thresholdTouched]);
  const configLogged = useRef(false);
  const studyConfig = useMemo(
    () => ({
      mode,
      model: effectiveModel,
      threshold: assisted ? threshold : null,
      one_click: assisted ? oneClick : null,
      one_click_locked: oneClickLocked,
      participant,
    }),
    [mode, assisted, effectiveModel, threshold, oneClick, oneClickLocked, participant],
  );
  useEffect(() => {
    if (!logger.current || !image || !project || (assisted && !status)) return;
    // The first config record must describe what the participant actually sees: wait until the
    // model-specific default threshold (and the locked study click mode) have been applied, so the
    // temporary initial values are never recorded.
    if (!configLogged.current && assisted) {
      if (!thresholdTouched && threshold !== modelDefaultThreshold) return;
      if (status?.study_mode && typeof status.study_one_click === "boolean" && oneClick !== status.study_one_click) return;
    }
    if (!configLogged.current) {
      log("config", studyConfig);
      configLogged.current = true;
    } else {
      log("config_change", studyConfig);
    }
    // participant name changes are not a configuration change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, effectiveModel, threshold, oneClick, image?.id, project?.id, status, modelDefaultThreshold, thresholdTouched]);

  // ---- visible annotations -----------------------------------------------------------------------
  const visible = useMemo(
    () => anns.filter((a) => a.status === "accepted" || (a.status === "pending" && assisted && (a.score ?? 1) >= threshold)),
    [anns, assisted, threshold],
  );
  const queue = useMemo(
    () => visible.filter((a) => a.status === "pending").sort((a, b) => (a.score ?? 0) - (b.score ?? 0)), // most uncertain first
    [visible],
  );
  const hiddenPending = anns.filter((a) => a.status === "pending" && (a.score ?? 1) < threshold).length;
  const selAnn = anns.find((a) => a.id === selected) ?? null;

  // ---- commands with undo ------------------------------------------------------------------------
  const pushCreate = useCallback(
    (created: Annotation) => {
      const ref = { ann: created };
      history.push({
        label: "create",
        undo: async () => {
          await api.deleteAnnotation(ref.ann.id);
          drop(ref.ann.id);
          setSelected(null);
        },
        redo: async () => {
          if (ref.ann.source === "manual") {
            ref.ann = await api.createAnnotation(ref.ann.image_id, { ...ref.ann, status: "accepted" });
          } else {
            ref.ann = await api.restoreAnnotation(ref.ann.id, "accepted");
          }
          upsert(ref.ann);
        },
      });
    },
    [history, drop, upsert],
  );

  const updateAnn = useCallback(
    async (before: Annotation, change: Partial<Annotation>, label = "edit") => {
      const after = await api.updateAnnotation(before.id, change);
      upsert(after);
      const prev: Partial<Annotation> = {};
      for (const k of Object.keys(change) as (keyof Annotation)[]) (prev as Record<string, unknown>)[k] = before[k];
      prev.edited = before.edited;
      history.push({
        label,
        undo: async () => upsert(await api.updateAnnotation(before.id, prev)),
        redo: async () => upsert(await api.updateAnnotation(before.id, { ...change })),
      });
      return after;
    },
    [history, upsert],
  );

  const removeAnn = useCallback(
    async (a: Annotation) => {
      await api.deleteAnnotation(a.id);
      drop(a.id);
      setSelected(null);
      const ref = { ann: a };
      history.push({
        label: a.source === "manual" ? "delete" : "reject",
        undo: async () => {
          ref.ann = a.source === "manual" ? await api.createAnnotation(a.image_id, { ...a, status: "accepted" }) : await api.restoreAnnotation(a.id, a.status);
          upsert(ref.ann);
        },
        redo: async () => {
          await api.deleteAnnotation(ref.ann.id);
          drop(ref.ann.id);
        },
      });
    },
    [history, drop, upsert],
  );

  const accept = useCallback(
    async (ids: number[]) => {
      if (!ids.length) return;
      const res = await api.bulkStatus(ids, "accepted");
      res.forEach(upsert);
      history.push({
        label: "accept",
        undo: async () => (await api.bulkStatus(ids, "pending")).forEach(upsert),
        redo: async () => (await api.bulkStatus(ids, "accepted")).forEach(upsert),
      });
    },
    [history, upsert],
  );

  // ---- AI actions ----------------------------------------------------------------------------------
  const suggest = useCallback(async () => {
    if (!image || !assisted) return;
    setBusy("AI is looking for objects…");
    try {
      const r = await api.suggest(image.id, { model: model || null, threshold: 0.05 });
      const fresh = await api.annotations(image.id);
      setAnns(fresh);
      const shown = r.created.filter((a) => (a.score ?? 1) >= threshold).length;
      setLastLatency(`${r.model}: ${Math.round(r.latency_ms)} ms`);
      log("ai_suggest", { model: r.model, proposals: r.created.length, shown, latency_ms: r.latency_ms });
      showToast(`${r.model} proposed ${r.created.length} objects (${shown} above threshold)`);
      history.clear();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(null);
    }
  }, [image, assisted, model, threshold, log, showToast, fail, history]);

  const runSam = useCallback(
    async (next: SamState) => {
      setSam(next);
      if (!image || !labelId || (!next.points.length && !next.box)) return;
      const target = next.targetId ? anns.find((a) => a.id === next.targetId) : null;
      // refining an existing object: its current box guides SAM unless the user drew a new one
      const targetBox = target ? [target.bbox[0], target.bbox[1], target.bbox[0] + target.bbox[2], target.bbox[1] + target.bbox[3]] : null;
      // 1-click mode: a first positive click (or a box) on a NEW object is saved immediately;
      // corrections are done with "Refine with clicks" or undone with Ctrl+Z
      const quick =
        oneClick && !target &&
        ((next.points.length === 1 && next.points[0].positive && !next.box) || (next.points.length === 0 && !!next.box));
      try {
        const r = await api.segment(image.id, {
          label_id: target?.label_id ?? labelId,
          points: next.points,
          box: next.box ?? targetBox,
          preview: !quick,
        });
        if (quick && r.annotation) {
          upsert(r.annotation);
          pushCreate(r.annotation);
          setSam({ points: [], box: null, preview: null, targetId: null });
          setLastLatency(`SAM 2.1 1-click: ${Math.round(r.latency_ms)} ms`);
          log("sam_commit", { latency_ms: r.latency_ms, points: next.points.length, box: !!next.box, one_click: true });
          return;
        }
        setSam((s) => ({ ...s, preview: r.segmentation }));
        setLastLatency(`SAM 2.1 click: ${Math.round(r.latency_ms)} ms`);
        log("sam_click", { latency_ms: r.latency_ms, points: next.points.length, refine: !!target });
      } catch (e) {
        fail(e);
      }
    },
    [image, labelId, anns, log, fail, oneClick, upsert, pushCreate],
  );

  const commitSam = useCallback(async () => {
    if (!image || !sam.preview || !labelId) return;
    const target = sam.targetId ? anns.find((a) => a.id === sam.targetId) : null;
    try {
      if (target) {
        await updateAnn(target, { segmentation: sam.preview, ...(target.status === "pending" ? { status: "accepted" } : {}) }, "sam refine");
        log("sam_refine", { points: sam.points.length });
      } else {
        const created = await api.createAnnotation(image.id, { label_id: labelId, segmentation: sam.preview, source: "sam2", kind: "polygon" });
        upsert(created);
        pushCreate(created);
        setSelected(created.id);
        log("sam_commit", { points: sam.points.length, box: !!sam.box });
      }
    } catch (e) {
      fail(e);
    }
    setSam({ points: [], box: null, preview: null, targetId: null });
  }, [image, sam, labelId, anns, updateAnn, upsert, pushCreate, log, fail]);

  // ---- review --------------------------------------------------------------------------------------
  const nextInQueue = useCallback(() => {
    if (!queue.length) return;
    const idx = queue.findIndex((a) => a.id === selected);
    const next = queue[(idx + 1) % queue.length];
    setSelected(next.id);
    canvas.current?.focusOn(next);
  }, [queue, selected]);

  const acceptSelected = useCallback(async () => {
    if (!selAnn || selAnn.status !== "pending") return;
    const rest = queue.filter((a) => a.id !== selAnn.id);
    await accept([selAnn.id]).catch(fail);
    log("accept", { score: selAnn.score });
    if (rest.length) {
      setSelected(rest[0].id);
      canvas.current?.focusOn(rest[0]);
    }
  }, [selAnn, queue, accept, log, fail]);

  const rejectOrDelete = useCallback(async () => {
    if (!selAnn) return;
    const wasPending = selAnn.status === "pending";
    const rest = queue.filter((a) => a.id !== selAnn.id);
    await removeAnn(selAnn).catch(fail);
    log(wasPending ? "reject" : "delete", { source: selAnn.source, score: selAnn.score });
    if (wasPending && rest.length) setSelected(rest[0].id);
  }, [selAnn, queue, removeAnn, log, fail]);

  const acceptAll = useCallback(async () => {
    const ids = queue.map((a) => a.id);
    await accept(ids).catch(fail);
    log("accept_all", { n: ids.length, threshold });
    showToast(`Accepted ${ids.length} proposals`);
  }, [queue, accept, log, threshold, showToast, fail]);

  const finish = useCallback(async () => {
    if (!image) return;
    try {
      // proposals hidden below the threshold count as rejected by the annotator's threshold choice
      const hidden = anns.filter((a) => a.status === "pending" && (!assisted || (a.score ?? 1) < threshold)).map((a) => a.id);
      // never shown to the user (below the threshold): recorded as such, not as a human rejection
      if (hidden.length) await api.bulkStatus(hidden, "rejected", "below_threshold");
      await api.setImageStatus(image.id, "done");
      log("done", { accepted: acceptedCount, auto_rejected: hidden.length });
      await logger.current?.end(acceptedCount);
      const nb = await api.neighbors(image.id, order);
      if (nb.next_todo && nb.next_todo !== image.id) nav(`/images/${nb.next_todo}`);
      else {
        showToast("All images are done 🎉");
        nav(`/projects/${image.project_id}`);
      }
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) showToast(`${queue.length} AI proposals still need review (A = accept, X = reject, Shift+A = accept all)`, true);
      else fail(e);
    }
  }, [image, anns, assisted, threshold, acceptedCount, order, nav, showToast, queue.length, log, fail]);

  // ---- keyboard ------------------------------------------------------------------------------------
  useEffect(() => {
    const onKey = async (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT") return;
      const k = e.key;
      const ctrl = e.ctrlKey || e.metaKey;
      let handled = true;
      if (ctrl && (k === "z" || k === "Z" || k === "y")) {
        // block the browser's own undo synchronously (it would otherwise undo typing in an input)
        e.preventDefault();
        const isRedo = e.shiftKey || k === "y";
        act("key", isRedo ? "redo" : "undo");
        const lab = isRedo ? await history.redo() : await history.undo();
        if (lab) { log(isRedo ? "redo" : "undo", { what: lab }); showToast(`${isRedo ? "Redo" : "Undo"}: ${lab}`); }
        return;
      } else if (ctrl) handled = false;
      else if (k === "v" || k === "V") setTool("select");
      else if ((k === "s" || k === "S") && assisted) setTool("sam");
      else if (k === "p" || k === "P") setTool("polygon");
      else if (k === "b" || k === "B") setTool("box");
      else if (k === "r" || k === "R") setTool("brush");
      else if (k === "h" || k === "H") setTool("pan");
      else if ((k === "g" || k === "G") && assisted) suggest();
      else if (k === "A" && e.shiftKey && assisted) acceptAll();
      else if (k === "a" && assisted) acceptSelected();
      else if (k === "x" || k === "X" || k === "Delete" || k === "Backspace") {
        if (tool === "polygon" && k === "Backspace") handled = canvas.current?.removeLastPoint() ?? false;
        else rejectOrDelete();
      } else if (k === "n" || k === "N" || k === "Tab") nextInQueue();
      else if (k === "Enter") {
        if (tool === "sam") commitSam();
        else if (tool === "polygon") canvas.current?.closePolygon();
        else if (selAnn?.status === "pending") acceptSelected();
      } else if (k === "Escape") {
        setSam({ points: [], box: null, preview: null, targetId: null });
        canvas.current?.cancelDrawing();
        setSelected(null);
      } else if (k === "f" || k === "F") {
        canvas.current?.fit();
        logger.current?.view("fit");
        e.preventDefault();
        return; // view gesture, not an annotation interaction
      }
      else if (k === "d" || k === "D") finish();
      else if (k === "[") setBrushSize((s) => Math.max(2, s - 2));
      else if (k === "]") setBrushSize((s) => Math.min(80, s + 2));
      else if (/^[1-9]$/.test(k) && project) {
        const lab = project.labels[Number(k) - 1];
        if (lab) {
          setLabelId(lab.id);
          if (selAnn && selAnn.label_id !== lab.id) updateAnn(selAnn, { label_id: lab.id }, "relabel").catch(fail);
        }
      } else handled = false;
      if (handled) {
        e.preventDefault();
        act("key", k);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [assisted, tool, selAnn, project, history, suggest, acceptAll, acceptSelected, rejectOrDelete, nextInQueue, commitSam, finish, updateAnn, log, act, showToast, fail]);

  if (!image || !project) return <div style={{ padding: 24 }} className="muted">Loading… {toast.node}</div>;
  const label = project.labels.find((l) => l.id === labelId) ?? project.labels[0];

  return (
    <div className="editor">
      <div className={`editor-top ${assisted ? "" : "mode-manual"}`}>
        <Link to={`/projects/${project.id}`}>← {project.name}</Link>
        <span className="muted">/ {image.file_name}</span>
        {neighbors && <span className="badge">{neighbors.position} / {neighbors.total}</span>}
        <button disabled={!neighbors?.prev} onClick={() => { logger.current?.nav("prev"); if (neighbors?.prev) nav(`/images/${neighbors.prev}`); }}>◀</button>
        <button disabled={!neighbors?.next} onClick={() => { logger.current?.nav("next"); if (neighbors?.next) nav(`/images/${neighbors.next}`); }}>▶</button>
        <span className="badge" title="Study configuration - logged with every session (sessions.csv: cfg_model, cfg_threshold, cfg_one_click)">
          {assisted ? `AI: ${effectiveModel} · threshold ${threshold.toFixed(2)}${thresholdTouched ? " (changed)" : ""} · ${oneClick ? "1-click" : "click+Enter"}` : "Manual – no AI"}
        </span>
        <div className="spacer" />
        <label className="row small" title="Shown in sessions.csv for the user study">
          Participant <input style={{ width: 90 }} value={participant} onChange={(e) => setParticipant(e.target.value)} placeholder="P1" />
        </label>
        <label className="row small" title="Manual mode hides all AI tools - used for the manual-vs-assisted comparison">
          Mode
          <select value={mode} onChange={(e) => setMode(e.target.value as StudyMode)}>
            <option value="assisted">AI-assisted</option>
            <option value="manual">Manual (no AI)</option>
          </select>
        </label>
        <button title="Undo (Ctrl+Z)" disabled={!history.canUndo} onClick={() => { act("ui", "undo"); history.undo().then((l) => l && log("undo", { what: l })); }}>↶</button>
        <button title="Redo (Ctrl+Shift+Z)" disabled={!history.canRedo} onClick={() => { act("ui", "redo"); history.redo().then((l) => l && log("redo", { what: l })); }}>↷</button>
        <button className="primary" onClick={() => { act("ui", "done"); finish(); }} title="Mark as done and open the next image (D)">✓ Done & next</button>
      </div>
      {!loggingOk && (
        <div className="warnbar">
          Interaction logging is failing (server or database not reachable). Do not continue a timed study trial – tell the study lead. Your annotations show an error message if they were not saved.
        </div>
      )}
      <div className="editor-body">
        <div className="toolbar">
          {TOOLS.map((t) => (
            <button key={t.id} title={`${t.title} (${t.key})`} className={tool === t.id ? "active" : ""} disabled={t.ai && !assisted} onClick={() => { act("ui", `tool_${t.id}`); setTool(t.id); }}>
              <span>{t.icon}<span className="key">{t.key}</span></span>
            </button>
          ))}
          <div style={{ flex: 1 }} />
          <button title="Fit image (F)" onClick={() => { logger.current?.view("fit"); canvas.current?.fit(); }}>⤢</button>
        </div>
        <div className="stage-wrap">
          <AnnotationCanvas
            ref={canvas}
            image={image}
            labels={project.labels}
            annotations={visible}
            selectedId={selected}
            tool={tool}
            activeLabel={label}
            sam={sam}
            brushSize={brushSize}
            onSelect={(id) => {
              setSelected(id);
              const a = anns.find((x) => x.id === id);
              if (a && tool === "select") setLabelId(a.label_id);
            }}
            onAction={(name) => act("canvas", name)}
            onView={(name) => logger.current?.view(name)}
            onSam={(s) => runSam({ ...s, preview: sam.preview, targetId: sam.targetId })}
            onCreatePolygon={async (flat) => {
              try {
                const a = await api.createAnnotation(image.id, { label_id: label.id, segmentation: [flat], kind: "polygon" });
                upsert(a);
                pushCreate(a);
                log("polygon_complete", { vertices: flat.length / 2 });
              } catch (e) { fail(e); }
            }}
            onCreateBox={async (bbox) => {
              try {
                const a = await api.createAnnotation(image.id, { label_id: label.id, kind: "box", bbox, segmentation: [] });
                upsert(a);
                pushCreate(a);
                log("box_complete", {});
              } catch (e) { fail(e); }
            }}
            onEditGeometry={async (a, seg) => {
              try {
                await updateAnn(a, { segmentation: seg }, "edit");
                log("edit_vertex", { source: a.source });
              } catch (e) { fail(e); }
            }}
            onBrush={async (png, target) => {
              try {
                const a = await api.saveMask(image.id, target?.label_id ?? label.id, png, target?.id);
                if (target) {
                  upsert(a);
                  const before = target;
                  history.push({
                    label: "brush",
                    undo: async () => upsert(await api.updateAnnotation(before.id, { segmentation: before.segmentation, edited: before.edited })),
                    redo: async () => upsert(await api.updateAnnotation(before.id, { segmentation: a.segmentation })),
                  });
                } else {
                  upsert(a);
                  pushCreate(a);
                  setSelected(a.id);
                }
                log("brush_stroke", { erase: false });
              } catch (e) {
                if (e instanceof ApiError && e.status === 410 && target) { drop(target.id); setSelected(null); }
                else fail(e);
              }
            }}
          />
          <div className="stage-hint">
            {busy ?? (tool === "sam"
              ? sam.targetId ? "Refining selected object: click inside (+) / Shift+click outside (−), Enter to save"
                : oneClick ? "1-click mode: every click (or box) saves one object · Ctrl+Z undoes · wrong mask? select it → Refine"
                : "Click an object (+), Shift+click to exclude (−), drag for a box, Enter to save"
              : tool === "polygon" ? "Click to add points · Enter / click first point to close · Backspace removes last point"
              : tool === "brush" ? `Brush ${brushSize}px · Shift = erase · [ ] size · paints into the selected object or a new one`
              : "Scroll to zoom · Space+drag to pan · G = AI suggest · A/X = accept/reject · N = next proposal · D = done")}
            {lastLatency && <span className="muted"> · {lastLatency}</span>}
          </div>
        </div>
        <ReviewPanel
          project={project}
          labelId={label?.id ?? null}
          onLabel={(id) => {
            act("ui", "label");
            setLabelId(id);
            if (selAnn && selAnn.label_id !== id) updateAnn(selAnn, { label_id: id }, "relabel").catch(fail);
          }}
          assisted={assisted}
          threshold={threshold}
          onThreshold={(v) => {
            setThreshold(v);
            setThresholdTouched(true);
            // a slider drag fires many change events: count it as ONE action
            if (thresholdTimer.current) window.clearTimeout(thresholdTimer.current);
            thresholdTimer.current = window.setTimeout(() => act("ui", "threshold", { value: v }), 600);
          }}
          queue={queue}
          hiddenPending={hiddenPending}
          accepted={visible.filter((a) => a.status === "accepted")}
          selected={selAnn}
          onPick={(a) => { act("ui", "pick"); setSelected(a.id); canvas.current?.focusOn(a); }}
          onSuggest={() => { act("ui", "ai_suggest"); suggest(); }}
          onAcceptAll={() => { act("ui", "accept_all"); acceptAll(); }}
          onAccept={() => { act("ui", "accept"); acceptSelected(); }}
          onReject={() => { act("ui", "reject"); rejectOrDelete(); }}
          onRefine={() => { act("ui", "refine"); if (selAnn) { setTool("sam"); setSam({ points: [], box: null, preview: null, targetId: selAnn.id }); } }}
          model={model}
          onModel={(m) => { act("ui", "model"); setModel(m); }}
          oneClick={oneClick}
          oneClickLocked={oneClickLocked}
          onOneClick={(v) => { act("ui", "one_click"); setOneClick(v); }}
          busy={!!busy}
        />
      </div>
      {toast.node}
    </div>
  );
}
