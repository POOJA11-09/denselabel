import { useState } from "react";
import { api } from "../lib/api";
import type { Job, ModelStatus, Project } from "../lib/types";
import { errText } from "./Toast";

/** Static facts about the bundled models. Benchmark numbers come from docs/RESULTS.md
 * (eval/reproduce.sh, MinneApple test split grouped by video; WGISD grapes) and are labelled
 * with their dataset - they are NOT a promise for other image domains. */
const MODELS = [
  {
    id: "sam3", name: "SAM 3", use: "AI Suggest: type a class name, get every matching object",
    when: "Common objects in any domain, works without training", license: "SAM License (gated on Hugging Face)",
    cite: "Carion et al., SAM 3: Segment Anything with Concepts, 2025",
    apples: "mask AP 0.324 · F1 0.757", grapes: "mask AP 0.536 · F1 0.719", speed: "≈ 0.59 s / image",
  },
  {
    id: "sam2", name: "SAM 2.1 (tiny)", use: "Click or box tool (S) and Refine: outlines the object you point at",
    when: "Any object, no class needed; fixing single objects", license: "Apache-2.0",
    cite: "Ravi et al., SAM 2: Segment Anything in Images and Videos, 2024",
    apples: "interactive (see simulated annotator)", grapes: "–", speed: "≈ 48 ms first click, 5 ms next clicks",
  },
  {
    id: "maskrcnn_project", name: "Project model (fine-tuned Mask R-CNN)", use: "AI Suggest after training on this project's Done images",
    when: "Special objects or label rules a general model does not know", license: "BSD-3-Clause (torchvision)",
    cite: "He et al., Mask R-CNN, ICCV 2017",
    apples: "mask AP 0.183 · F1 0.452 (470 training images)", grapes: "–", speed: "≈ 0.17 s / image",
  },
  {
    id: "maskrcnn_coco", name: "Mask R-CNN (COCO)", use: "AI Suggest for labels that are COCO classes (dog, car, person, apple …)",
    when: "Everyday objects, fallback without GPU", license: "BSD-3-Clause (torchvision)",
    cite: "He et al., Mask R-CNN, ICCV 2017; COCO (Lin et al., 2014)",
    apples: "mask AP 0.202 · F1 0.421", grapes: "–", speed: "≈ 0.43 s / image",
  },
];

export function ModelInfoPanel({ status }: { status: ModelStatus | null }) {
  return (
    <div className="card" style={{ marginTop: 16 }}>
      <h2>AI models in DenseLabel</h2>
      <p className="muted small">
        All models run locally (no external AI service). Benchmark columns were measured offline on
        MinneApple (apples, test split by video) and WGISD (grapes) on an RTX A6000 – they describe those
        datasets only. Use “Compare models on this project” to see which model works best on <i>your</i> images.
      </p>
      <table>
        <thead><tr><th>Model</th><th>What it does</th><th>Best for</th><th>Apples (benchmark)</th><th>Grapes (no training)</th><th>Speed (GPU)</th><th>License · source</th></tr></thead>
        <tbody>
          {MODELS.map((m) => {
            const st = status?.models?.[m.id];
            return (
              <tr key={m.id}>
                <td><b>{m.name}</b>{st && <div className="small muted">{st.enabled ? "available" : "not available here"}</div>}</td>
                <td className="small">{m.use}</td>
                <td className="small">{m.when}</td>
                <td className="small">{m.apples}</td>
                <td className="small">{m.grapes}</td>
                <td className="small">{m.speed}</td>
                <td className="small">{m.license}<div className="muted">{m.cite}</div></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

type Row = { model: string; status: string; reason?: string; threshold?: number; images?: number; precision?: number; recall?: number; f1?: number; mean_iou_matched?: number | null; median_ms_per_image?: number | null };

export function CompareModelsCard({ project, jobs, reloadJobs, toast }: {
  project: Project; jobs: Job[]; reloadJobs: () => void; toast: { show: (m: string, err?: boolean) => void };
}) {
  const [maxImages, setMaxImages] = useState(20);
  const job = jobs.find((j) => j.type === "compare_models");
  const busy = job && (job.status === "queued" || job.status === "running");
  const res = job?.status === "done" ? (job.result as Record<string, any>) : null;
  const rows: Row[] = res?.models ?? [];
  const pct = (v?: number | null) => (typeof v === "number" ? `${(v * 100).toFixed(1)} %` : "–");
  return (
    <div className="card" style={{ marginTop: 16 }}>
      <h2>Compare models on this project</h2>
      <p className="muted small">
        Runs every available model on images marked <b>Done</b> ({project.done_count} now) and compares its
        proposals with your accepted annotations (match at IoU ≥ 0.5, per label, each model at its configured
        threshold). Images used to train the project model are excluded for all models.
      </p>
      <div className="row">
        <label className="field">Max. images<input type="number" min={1} max={200} value={maxImages} onChange={(e) => setMaxImages(+e.target.value)} /></label>
        <button className="primary" disabled={!!busy || (project.done_count ?? 0) < 1} onClick={async () => {
          try { await api.compareModels(project.id, maxImages); reloadJobs(); toast.show("Comparison started"); } catch (e) { toast.show(errText(e), true); }
        }}>{busy ? `Comparing… ${Math.round((job?.progress ?? 0) * 100)} %` : "Compare models"}</button>
      </div>
      {job?.status === "failed" && <div className="warnbar" style={{ marginTop: 8 }}>Comparison failed: {job.message}</div>}
      {res && (
        <>
          <div className="small" style={{ marginTop: 10 }}>
            {res.reference_images} reference images{res.excluded_training_images ? `, ${res.excluded_training_images} excluded (project model training/validation)` : ""} · project model: {res.project_model}
          </div>
          {(res.warnings ?? []).map((w: string) => <div key={w} className="notebar" style={{ marginTop: 6 }}>{w}</div>)}
          <table style={{ marginTop: 8 }}>
            <thead><tr><th>Model</th><th>Threshold</th><th>Precision</th><th>Recall</th><th>F1</th><th>mean IoU</th><th>Time / image</th></tr></thead>
            <tbody>
              {rows.map((r) => r.status === "ok" ? (
                <tr key={r.model}>
                  <td><b>{r.model}</b>{res.best_f1 === r.model && <span className="badge done" style={{ marginLeft: 6 }}>best F1</span>}</td>
                  <td>{r.threshold}</td><td>{pct(r.precision)}</td><td>{pct(r.recall)}</td><td>{pct(r.f1)}</td>
                  <td>{typeof r.mean_iou_matched === "number" ? r.mean_iou_matched.toFixed(3) : "–"}</td>
                  <td>{r.median_ms_per_image != null ? `${r.median_ms_per_image} ms` : "–"}</td>
                </tr>
              ) : (
                <tr key={r.model}><td><b>{r.model}</b></td><td colSpan={6} className="muted small">skipped – {r.reason}</td></tr>
              ))}
            </tbody>
          </table>
          <div className="muted small" style={{ marginTop: 6 }}>Measured on this project's annotations only; small numbers of images give uncertain results.</div>
        </>
      )}
    </div>
  );
}
