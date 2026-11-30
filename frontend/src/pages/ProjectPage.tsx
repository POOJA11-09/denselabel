import { useCallback, useEffect, useRef, useState } from "react";
import { Link, NavLink, Route, Routes, useNavigate, useParams } from "react-router-dom";
import { api } from "../lib/api";
import { apiUrl } from "../lib/base";
import type { ImageInfo, Job, Label, ModelStatus, ModelVersion, Project } from "../lib/types";
import { errText, useToast } from "../components/Toast";
import { ModelBadge } from "./ProjectsPage";
import { CompareModelsCard, ModelInfoPanel } from "../components/ModelComparison";

const MODEL_NAMES: Record<string, string> = {
  auto: "Automatic (SAM 3 on GPU, else project model, else COCO Mask R-CNN)",
  sam3: "SAM 3 – text prompt, open vocabulary",
  maskrcnn_project: "Project model – fine-tuned Mask R-CNN",
  maskrcnn_coco: "Mask R-CNN (COCO) – zero-shot, COCO classes only",
};

export default function ProjectPage() {
  const pid = Number(useParams().projectId);
  const [project, setProject] = useState<Project | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const toast = useToast();

  const showToast = toast.show;
  const reload = useCallback(() => api.project(pid).then(setProject).catch((e) => showToast(errText(e), true)), [pid, showToast]);
  const reloadJobs = useCallback(() => api.jobs(pid).then(setJobs).catch(() => undefined), [pid]);

  useEffect(() => {
    reload();
    reloadJobs();
    api.aiStatus().then(setStatus).catch(() => undefined);
  }, [reload, reloadJobs]);

  // poll while a job is running
  const running = jobs.some((j) => j.status === "queued" || j.status === "running");
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => {
      reloadJobs();
      reload();
    }, 2000);
    return () => window.clearInterval(t);
  }, [running, reloadJobs, reload]);

  if (!project) return <div className="muted">Loading…</div>;
  const ctx = { project, reload, jobs, reloadJobs, toast, status };

  return (
    <div>
      <div className="row">
        <div>
          <div className="small"><Link to="/">Projects</Link> /</div>
          <h1>{project.name}</h1>
          <div className="muted">{project.description}</div>
        </div>
        <div className="spacer" />
        {status && <ModelBadge status={status} />}
      </div>
      <JobsBar jobs={jobs} />
      <nav className="tabs">
        <NavLink end to="" className={({ isActive }) => (isActive ? "on" : "")}>Images</NavLink>
        <NavLink to="labels" className={({ isActive }) => (isActive ? "on" : "")}>Labels & AI</NavLink>
        <NavLink to="models" className={({ isActive }) => (isActive ? "on" : "")}>Models</NavLink>
        <NavLink to="stats" className={({ isActive }) => (isActive ? "on" : "")}>Statistics</NavLink>
        <NavLink to="export" className={({ isActive }) => (isActive ? "on" : "")}>Export</NavLink>
      </nav>
      <Routes>
        <Route index element={<ImagesTab {...ctx} />} />
        <Route path="labels" element={<LabelsTab {...ctx} />} />
        <Route path="models" element={<ModelsTab {...ctx} />} />
        <Route path="stats" element={<StatsTab {...ctx} />} />
        <Route path="export" element={<ExportTab {...ctx} />} />
      </Routes>
      {toast.node}
    </div>
  );
}

type Ctx = {
  project: Project;
  reload: () => void;
  jobs: Job[];
  reloadJobs: () => void;
  toast: ReturnType<typeof useToast>;
  status: ModelStatus | null;
};

function JobsBar({ jobs }: { jobs: Job[] }) {
  const active = jobs.filter((j) => j.status === "queued" || j.status === "running");
  const failed = jobs.filter((j) => j.status === "failed").slice(0, 1);
  if (!active.length && !failed.length) return null;
  return (
    <div className="card" style={{ marginTop: 12 }}>
      {active.map((j) => (
        <div key={j.id} style={{ marginBottom: 6 }}>
          <div className="row small"><b>{j.type}</b> <span className="muted">{j.status} – {j.message}</span></div>
          <div className="progress"><div style={{ width: `${Math.round(j.progress * 100)}%` }} /></div>
        </div>
      ))}
      {failed.map((j) => (
        <div key={j.id} className="error small">Last job "{j.type}" failed: {j.message}</div>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------
function ImagesTab({ project, reload, reloadJobs, toast }: Ctx) {
  const [images, setImages] = useState<ImageInfo[]>([]);
  const [order, setOrder] = useState<"id" | "uncertainty">(() => (localStorage.getItem("dl_order") as "id") || "id");
  const [over, setOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const nav = useNavigate();

  const showToast = toast.show;
  const load = useCallback(() => api.images(project.id, order).then(setImages).catch((e) => showToast(errText(e), true)), [project.id, order, showToast]);
  useEffect(() => {
    load();
    localStorage.setItem("dl_order", order);
  }, [load, order]);

  const upload = async (files: File[]) => {
    const imgs = files.filter((f) => /\.(jpe?g|png|bmp|tiff?|webp)$/i.test(f.name));
    if (!imgs.length) return;
    setUploading(true);
    try {
      for (let i = 0; i < imgs.length; i += 20) await api.upload(project.id, imgs.slice(i, i + 20)); // batches of 20
      toast.show(`Uploaded ${imgs.length} images`);
      load();
      reload();
    } catch (e) {
      toast.show(errText(e), true);
    } finally {
      setUploading(false);
    }
  };

  const firstTodo = images.find((i) => i.status !== "done");
  return (
    <div>
      <div
        className={`dropzone ${over ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); upload(Array.from(e.dataTransfer.files)); }}
      >
        {uploading ? "Uploading…" : "Drop images here or "}
        {!uploading && <button onClick={() => input.current?.click()}>choose files</button>}
        <input ref={input} type="file" multiple accept="image/*" hidden onChange={(e) => upload(Array.from(e.target.files ?? []))} />
      </div>
      <div className="row" style={{ margin: "16px 0" }}>
        <button className="primary" disabled={!firstTodo} onClick={() => firstTodo && nav(`/images/${firstTodo.id}`)}>
          ▶ Start annotating
        </button>
        <button onClick={async () => { await api.suggestAll(project.id).catch((e) => toast.show(errText(e), true)); reloadJobs(); }}>
          ✨ Pre-label all unlabeled images
        </button>
        <button
          title="Active learning: run the model on every unfinished image and sort by how unsure it is"
          onClick={async () => { await api.scoreImages(project.id).catch((e) => toast.show(errText(e), true)); reloadJobs(); setOrder("uncertainty"); }}
        >
          🎯 Find most informative images
        </button>
        <div className="spacer" />
        <label className="row small">
          Order
          <select value={order} onChange={(e) => setOrder(e.target.value as "id")}>
            <option value="id">Upload order</option>
            <option value="uncertainty">Most informative first</option>
          </select>
        </label>
        <button onClick={load}>↻</button>
      </div>
      <div className="thumbs">
        {images.map((img) => (
          <Link key={img.id} to={`/images/${img.id}`} className="thumb">
            <img src={api.thumbUrl(img.id)} alt={img.file_name} loading="lazy" />
            <div className="meta">
              <span className="name" title={img.file_name}>{img.file_name}</span>
              <span className={`badge ${img.status}`}>{img.status.replace("_", " ")}</span>
            </div>
            <div className="meta small muted">
              {img.annotation_count} objects
              {img.pending_count > 0 && <span className="badge pending">{img.pending_count} to review</span>}
              {img.uncertainty !== null && <span title="uncertainty score">U={img.uncertainty.toFixed(1)}</span>}
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------
function LabelsTab({ project, reload, toast, status }: Ctx) {
  const [newName, setNewName] = useState("");
  const save = async (l: Label) => {
    try {
      await api.updateLabel(project.id, l);
      reload();
      toast.show("Saved");
    } catch (e) {
      toast.show(errText(e), true);
    }
  };
  return (
    <div className="grid2">
      <div className="card">
        <h2>Labels</h2>
        <p className="muted small">
          The <b>prompt</b> is the text sent to SAM 3 (e.g. "red apple" or "grape cluster"). Leave it empty to use the label name.
          Keys <kbd>1</kbd>–<kbd>9</kbd> select labels in the editor.
        </p>
        <table>
          <thead><tr><th></th><th>Name</th><th>AI prompt</th><th></th></tr></thead>
          <tbody>
            {project.labels.map((l) => <LabelRow key={l.id} label={l} onSave={save} onDelete={async () => {
              try { await api.deleteLabel(project.id, l.id); reload(); } catch (e) { toast.show(errText(e), true); }
            }} />)}
          </tbody>
        </table>
        <form className="row" style={{ marginTop: 12 }} onSubmit={async (e) => {
          e.preventDefault();
          try { await api.addLabel(project.id, { name: newName, prompt: "" }); setNewName(""); reload(); } catch (err) { toast.show(errText(err), true); }
        }}>
          <input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="new label" required />
          <button type="submit">Add label</button>
        </form>
      </div>
      <div className="card">
        <h2>AI assistant for “AI Suggest”</h2>
        {Object.entries(MODEL_NAMES).map(([k, v]) => (
          <label key={k} className="row" style={{ marginBottom: 6 }}>
            <input type="radio" name="model" checked={project.suggest_model === k} onChange={async () => {
              await api.updateProject(project.id, { suggest_model: k }); reload();
            }} />
            {v}
            {status?.models[k] && !status.models[k].enabled && <span className="badge">unavailable</span>}
          </label>
        ))}
        <p className="muted small">
          Interactive clicks always use SAM 2.1 (fast, works on CPU). Unavailable models: {status ? Object.entries(status.models).filter(([, m]) => !m.enabled).map(([k, m]) => `${k} (${m.note})`).join("; ") || "none" : "…"}
        </p>
        <button onClick={async () => { toast.show("Loading models… this can take a minute the first time"); const r = await api.warmup(); toast.show(JSON.stringify(r)); }}>
          Load models now
        </button>
      </div>
    </div>
  );
}

function LabelRow({ label, onSave, onDelete }: { label: Label; onSave: (l: Label) => void; onDelete: () => void }) {
  const [l, setL] = useState(label);
  const dirty = JSON.stringify(l) !== JSON.stringify(label);
  return (
    <tr>
      <td><input type="color" value={l.color} onChange={(e) => setL({ ...l, color: e.target.value })} /></td>
      <td><input value={l.name} onChange={(e) => setL({ ...l, name: e.target.value })} /></td>
      <td><input value={l.prompt} placeholder={l.name} onChange={(e) => setL({ ...l, prompt: e.target.value })} /></td>
      <td className="row">
        <button disabled={!dirty} onClick={() => onSave(l)}>Save</button>
        <button className="danger" onClick={onDelete}>✕</button>
      </td>
    </tr>
  );
}

// ------------------------------------------------------------------------------------------------
function ModelsTab(ctx: Ctx) {
  return (
    <div>
      <TrainSection {...ctx} />
      <CompareModelsCard project={ctx.project} jobs={ctx.jobs} reloadJobs={ctx.reloadJobs} toast={ctx.toast} />
      <ModelInfoPanel status={ctx.status} />
    </div>
  );
}

function TrainSection({ project, reload, jobs, reloadJobs, toast }: Ctx) {
  const [models, setModels] = useState<ModelVersion[]>([]);
  const [p, setP] = useState({ epochs: 12, lr: 0.005, batch_size: 2, val_fraction: 0.15 });
  const load = useCallback(() => api.models(project.id).then(setModels).catch(() => undefined), [project.id]);
  const lastTrain = jobs.find((j) => j.type === "train");
  useEffect(() => { load(); }, [load, lastTrain?.status]);

  const fmt = (v: unknown) => (typeof v === "number" ? v.toFixed(3) : "–");
  return (
    <div className="grid2">
      <div className="card">
        <h2>Train a project model</h2>
        <p className="muted small">
          Fine-tunes Mask R-CNN (ResNet-50-FPN v2, COCO-pretrained) on all images marked <b>done</b> ({project.done_count} now).
          A part of them is held out for validation and the best epoch (by mask AP) is kept. Training needs a GPU to be practical.
        </p>
        <div className="row">
          <label className="field">Epochs<input type="number" min={1} value={p.epochs} onChange={(e) => setP({ ...p, epochs: +e.target.value })} /></label>
          <label className="field">Learning rate<input type="number" step="0.001" value={p.lr} onChange={(e) => setP({ ...p, lr: +e.target.value })} /></label>
          <label className="field">Batch<input type="number" min={1} value={p.batch_size} onChange={(e) => setP({ ...p, batch_size: +e.target.value })} /></label>
          <label className="field">Validation share<input type="number" step="0.05" value={p.val_fraction} onChange={(e) => setP({ ...p, val_fraction: +e.target.value })} /></label>
        </div>
        <button className="primary" style={{ marginTop: 12 }} disabled={(project.done_count ?? 0) < 2} onClick={async () => {
          try { await api.train(project.id, p); reloadJobs(); toast.show("Training started"); } catch (e) { toast.show(errText(e), true); }
        }}>Train model</button>
      </div>
      <div className="card">
        <h2>Model versions</h2>
        <table>
          <thead><tr><th>Version</th><th>Status</th><th>Train/Val imgs</th><th>val mask AP</th><th>AP50</th><th></th></tr></thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id}>
                <td>v{m.version}</td>
                <td>{m.status}</td>
                <td>{String(m.metrics.train_images ?? "–")}/{String(m.metrics.val_images ?? "–")}</td>
                <td>{fmt(m.metrics.val_segm_AP)}</td>
                <td>{fmt(m.metrics.val_segm_AP50)}</td>
                <td>
                  {m.status === "done" && (project.active_model_version_id === m.id ? <span className="badge done">active</span> : (
                    <button onClick={async () => { await api.updateProject(project.id, { active_model_version_id: m.id }); reload(); }}>Use</button>
                  ))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {models.length === 0 && <div className="muted small">No models yet.</div>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------
function StatsTab({ project }: Ctx) {
  const [s, setS] = useState<Record<string, any> | null>(null);
  useEffect(() => { api.stats(project.id).then(setS).catch(() => undefined); }, [project.id]);
  if (!s) return <div className="muted">Loading…</div>;
  const ai = s.ai_proposals;
  const pct = (v: number | null) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);
  return (
    <div>
      <div className="cards">
        <div className="card"><div className="muted small">AI proposals reviewed</div><div className="kpi">{ai.total - ai.pending}</div></div>
        <div className="card"><div className="muted small">Accepted (with or without edits)</div><div className="kpi">{pct(ai.acceptance_rate)}</div></div>
        <div className="card"><div className="muted small">Accepted without any edit</div><div className="kpi">{pct(ai.unedited_rate)}</div></div>
        <div className="card"><div className="muted small">Time saved per object (median, assisted vs manual)</div><div className="kpi">{s.time_saved_per_object_percent === null ? "–" : `${s.time_saved_per_object_percent}%`}</div></div>
      </div>
      <div className="grid2" style={{ marginTop: 16 }}>
        <div className="card">
          <h2>Annotation sessions</h2>
          <table>
            <thead><tr><th>Mode</th><th>Sessions</th><th>Median active time</th><th>Median interactions</th><th>s / object</th></tr></thead>
            <tbody>
              {Object.entries(s.sessions as Record<string, any>).map(([mode, v]) => (
                <tr key={mode}><td>{mode}</td><td>{v.sessions}</td><td>{v.median_active_seconds}s</td><td>{v.median_interactions}</td><td>{v.median_seconds_per_object ?? "–"}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Raw data for the report: <a href={apiUrl(`/api/projects/${project.id}/sessions.csv`)}>sessions.csv</a> · <a href={apiUrl(`/api/projects/${project.id}/events.csv`)}>events.csv</a> · <a href={apiUrl(`/api/projects/${project.id}/provenance.csv`)} title="What happened to every AI proposal: accepted unchanged, corrected, rejected">provenance.csv</a></p>
        </div>
        <div className="card">
          <h2>Final annotations by source</h2>
          <table><tbody>
            {Object.entries(s.final_annotations_by_source as Record<string, number>).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v}</td></tr>)}
          </tbody></table>
          <p className="muted small">AI proposals: {ai.accepted_unedited} accepted unchanged, {ai.accepted_edited} corrected, {ai.rejected} rejected, {ai.pending} still pending.</p>
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------
function ExportTab({ project, toast }: Ctx) {
  const [onlyDone, setOnlyDone] = useState(true);
  const [rle, setRle] = useState(false);
  const [cloneName, setCloneName] = useState("");
  const nav = useNavigate();
  return (
    <div className="grid2">
      <div className="card">
        <h2>Export dataset</h2>
        <p className="muted small">ZIP with <code>images/</code>, COCO <code>annotations/instances.json</code>, YOLO-seg <code>labels/</code> + <code>data.yaml</code> and a dataset card. Only accepted annotations are exported.</p>
        <label className="row"><input type="checkbox" checked={onlyDone} onChange={(e) => setOnlyDone(e.target.checked)} /> Only images marked as done ({project.done_count})</label>
        <label className="row"><input type="checkbox" checked={rle} onChange={(e) => setRle(e.target.checked)} /> COCO masks as RLE instead of polygons</label>
        <a className="btn primary" style={{ marginTop: 12 }} href={apiUrl(`/api/projects/${project.id}/export?only_done=${onlyDone}&rle=${rle}`)}>⬇ Download ZIP</a>
      </div>
      <div className="card">
        <h2>Copy project for a user study</h2>
        <p className="muted small">Creates an empty copy with the same images and labels, e.g. one per participant.</p>
        <div className="row">
          <input value={cloneName} onChange={(e) => setCloneName(e.target.value)} placeholder={`${project.name} – P1`} />
          <button disabled={!cloneName} onClick={async () => {
            try { const p = await api.cloneProject(project.id, cloneName); nav(`/projects/${p.id}`); } catch (e) { toast.show(errText(e), true); }
          }}>Copy</button>
        </div>
      </div>
    </div>
  );
}
