import type { Annotation, Project } from "../lib/types";

interface Props {
  project: Project;
  labelId: number | null;
  onLabel: (id: number) => void;
  assisted: boolean;
  threshold: number;
  onThreshold: (v: number) => void;
  queue: Annotation[];
  hiddenPending: number;
  accepted: Annotation[];
  selected: Annotation | null;
  onPick: (a: Annotation) => void;
  onSuggest: () => void;
  onAcceptAll: () => void;
  onAccept: () => void;
  onReject: () => void;
  onRefine: () => void;
  model: string;
  onModel: (m: string) => void;
  oneClick: boolean;
  oneClickLocked?: boolean;
  onOneClick: (v: boolean) => void;
  busy: boolean;
}

export default function ReviewPanel(p: Props) {
  const labelName = (id: number) => p.project.labels.find((l) => l.id === id)?.name ?? "?";
  const color = (id: number) => p.project.labels.find((l) => l.id === id)?.color ?? "#999";
  return (
    <aside className="side">
      <section className="labels">
        <h3 style={{ marginTop: 0 }}>Labels</h3>
        {p.project.labels.map((l, i) => (
          <div key={l.id} className={`lab ${l.id === p.labelId ? "on" : ""}`} onClick={() => p.onLabel(l.id)}>
            <span className="swatch" style={{ background: l.color }} />
            <span style={{ flex: 1 }}>{l.name}</span>
            {i < 9 && <kbd>{i + 1}</kbd>}
          </div>
        ))}
      </section>

      {p.assisted ? (
        <section>
          <h3 style={{ marginTop: 0 }}>AI assistant</h3>
          <div className="row">
            <button className="primary" disabled={p.busy} onClick={p.onSuggest} title="Propose masks for every object of every label (G)">
              ✨ AI Suggest <kbd>G</kbd>
            </button>
            <select value={p.model} onChange={(e) => p.onModel(e.target.value)} title="Model for this image (default: project setting)">
              <option value="">project default</option>
              <option value="sam3">SAM 3</option>
              <option value="maskrcnn_project">project model</option>
              <option value="maskrcnn_coco">COCO Mask R-CNN</option>
            </select>
          </div>
          <label className="field" style={{ marginTop: 10 }}>
            Show proposals with confidence ≥ {p.threshold.toFixed(2)}
            <input type="range" min={0.05} max={0.95} step={0.05} value={p.threshold} onChange={(e) => p.onThreshold(Number(e.target.value))} />
          </label>
          <label className="row small" style={{ marginTop: 8 }} title="In the AI click tool (S): each click on a new object saves it immediately, no Enter needed">
            <input type="checkbox" checked={p.oneClick} disabled={p.oneClickLocked} onChange={(e) => p.onOneClick(e.target.checked)} />
            1-click add with tool <kbd>S</kbd> (no Enter){p.oneClickLocked && " – fixed for the study"}
          </label>
          {p.hiddenPending > 0 && <div className="muted small">{p.hiddenPending} low-confidence proposals hidden (rejected when you press Done)</div>}

          <h3>
            Review queue <span className="badge pending">{p.queue.length}</span>
          </h3>
          <div className="muted small">Least certain first. <kbd>A</kbd> accept · <kbd>X</kbd> reject · <kbd>N</kbd> next</div>
          <div className="row" style={{ margin: "6px 0" }}>
            <button disabled={!p.queue.length} onClick={p.onAcceptAll} title="Accept all visible proposals (Shift+A)">Accept all visible</button>
          </div>
          <div className="queue">
            {p.queue.map((a) => (
              <div key={a.id} className={`qitem ${p.selected?.id === a.id ? "on" : ""}`} onClick={() => p.onPick(a)}>
                <span className="swatch" style={{ background: color(a.label_id) }} />
                <span style={{ width: 54 }}>{labelName(a.label_id)}</span>
                <div style={{ flex: 1 }}><div className="bar" style={{ width: `${Math.round((a.score ?? 0) * 100)}%` }} /></div>
                <span className="muted">{(a.score ?? 0).toFixed(2)}</span>
              </div>
            ))}
            {!p.queue.length && <div className="muted small">Nothing to review.</div>}
          </div>
        </section>
      ) : (
        <section>
          <h3 style={{ marginTop: 0 }}>Manual mode</h3>
          <div className="muted small">AI tools are switched off. Use this mode only for the manual baseline of the user study.</div>
        </section>
      )}

      <section>
        <h3 style={{ marginTop: 0 }}>Selected</h3>
        {p.selected ? (
          <div className="small">
            <div className="row"><span className="swatch" style={{ background: color(p.selected.label_id) }} /> {labelName(p.selected.label_id)} · {p.selected.source}{p.selected.edited ? " (edited)" : ""}</div>
            <div className="muted">score {p.selected.score?.toFixed(2) ?? "–"} · area {Math.round(p.selected.area)} px · {p.selected.status}</div>
            <div className="row" style={{ marginTop: 6 }}>
              {p.selected.status === "pending" && <button onClick={p.onAccept}>✓ Accept</button>}
              {p.assisted && <button onClick={p.onRefine} title="Fix this mask with clicks">✦ Refine with clicks</button>}
              <button className="danger" onClick={p.onReject}>{p.selected.status === "pending" ? "✕ Reject" : "🗑 Delete"}</button>
            </div>
          </div>
        ) : (
          <div className="muted small">Click an object (tool V) to select it.</div>
        )}
      </section>

      <section>
        <h3 style={{ marginTop: 0 }}>Objects on this image <span className="badge done">{p.accepted.length}</span></h3>
        <div className="queue">
          {p.accepted.map((a) => (
            <div key={a.id} className={`qitem ${p.selected?.id === a.id ? "on" : ""}`} onClick={() => p.onPick(a)}>
              <span className="swatch" style={{ background: color(a.label_id) }} />
              <span style={{ flex: 1 }}>{labelName(a.label_id)} #{a.id}</span>
              <span className="muted">{a.source}{a.edited ? "*" : ""}</span>
            </div>
          ))}
        </div>
      </section>

      <section style={{ border: 0 }}>
        <h3 style={{ marginTop: 0 }}>Shortcuts</h3>
        <table className="help"><tbody>
          <tr><td><kbd>V</kbd> <kbd>S</kbd> <kbd>P</kbd> <kbd>B</kbd> <kbd>R</kbd></td><td>select · AI click · polygon · box · brush</td></tr>
          <tr><td><kbd>Enter</kbd></td><td>close polygon / save AI mask / accept</td></tr>
          <tr><td><kbd>Ctrl</kbd>+<kbd>Z</kbd></td><td>undo (Shift = redo)</td></tr>
          <tr><td><kbd>F</kbd> · <kbd>Space</kbd></td><td>fit image · hold to pan</td></tr>
          <tr><td><kbd>D</kbd></td><td>done & next image</td></tr>
        </tbody></table>
      </section>
    </aside>
  );
}
