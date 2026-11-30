import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import type { ModelStatus, Project } from "../lib/types";
import { errText, useToast } from "../components/Toast";

export default function ProjectsPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [labels, setLabels] = useState("");
  const toast = useToast();
  const nav = useNavigate();

  const load = () => api.projects().then(setProjects).catch((e) => toast.show(errText(e), true));
  useEffect(() => {
    load();
    api.aiStatus().then(setStatus).catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const create = async (e: React.FormEvent) => {
    e.preventDefault();
    const labs = labels
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .map((n) => ({ name: n, prompt: "" }));
    try {
      const p = await api.createProject(name, description, labs);
      nav(`/projects/${p.id}`);
    } catch (err) {
      toast.show(errText(err), true);
    }
  };

  return (
    <div>
      <div className="row" style={{ marginBottom: 16 }}>
        <div>
          <h1>Projects</h1>
          <div className="muted">Upload images, let the model propose every object, review and export.</div>
        </div>
        <div className="spacer" />
        {status && <ModelBadge status={status} />}
      </div>
      <div className="grid2" style={{ gridTemplateColumns: "2fr 1fr" }}>
        <div className="cards">
          {projects.length === 0 && <div className="muted">No projects yet - create one on the right.</div>}
          {projects.map((p) => (
            <Link to={`/projects/${p.id}`} key={p.id} className="card" style={{ color: "inherit" }}>
              <h2>{p.name}</h2>
              <div className="row small muted">
                {p.labels.map((l) => (
                  <span key={l.id} className="row" style={{ gap: 4 }}>
                    <span className="swatch" style={{ background: l.color }} /> {l.name}
                  </span>
                ))}
              </div>
              <div className="row small" style={{ marginTop: 10 }}>
                <span className="badge">{p.image_count} images</span>
                <span className="badge done">{p.done_count} done</span>
                <span className="badge">{p.annotation_count} objects</span>
              </div>
            </Link>
          ))}
        </div>
        <form className="card" onSubmit={create} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h2>New project</h2>
          <label className="field">
            Name
            <input required value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Street scenes 2026" />
          </label>
          <label className="field">
            Description
            <textarea value={description} onChange={(e) => setDescription(e.target.value)} rows={2} />
          </label>
          <label className="field">
            Labels (comma separated, at least one) – any classes you need; each name is also the AI text prompt
            <input required value={labels} onChange={(e) => setLabels(e.target.value)} placeholder="e.g. car, person  ·  cat, dog  ·  bottle, can" />
          </label>
          <button className="primary" type="submit">Create project</button>
        </form>
      </div>
      {toast.node}
    </div>
  );
}

export function ModelBadge({ status }: { status: ModelStatus }) {
  const on = Object.entries(status.models).filter(([, m]) => m.enabled).map(([k]) => k);
  return (
    <div className="card small" title={JSON.stringify(status.models, null, 2)}>
      <b>Compute:</b> {status.device.toUpperCase()} · <b>Models:</b> {on.join(", ") || "none"}
    </div>
  );
}
