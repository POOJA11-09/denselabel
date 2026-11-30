/**
 * Interaction logger for the manual-vs-assisted effort study.
 *
 * Counted interactions (each deliberate action is logged exactly ONCE):
 *   action("canvas", ...)  annotation gestures on the image
 *   action("ui", ...)      toolbar / review-panel buttons and controls
 *   action("key", ...)     keyboard shortcuts
 * Not counted:  nav (previous/next image), view (zoom/pan/fit, throttled) and semantic detail
 * events (log("accept"), log("ai_suggest") ...) that describe what an action did.
 *
 * Active time (primary productivity measure): gaps longer than IDLE_MS between two activities
 * are not counted, so a pause does not distort the measurement. View gestures count as activity.
 *
 * Reliability: events are sent in batches; failed batches are kept (also in localStorage) and
 * retried. If logging fails for longer than WARN_AFTER_MS the editor shows a red warning, and the
 * number of unsaved batches is stored with the session so it can be excluded from the analysis.
 */
import { api } from "./api";
import { apiUrl } from "./base";

const IDLE_MS = 30_000;
const FLUSH_MS = 3_000;
const WARN_AFTER_MS = 30_000;
const VIEW_THROTTLE_MS = 1_000;
const PENDING_PREFIX = "dl_pending_events_";

type Ev = { t_ms: number; type: string; payload: Record<string, unknown> };
export type ActionKind = "canvas" | "ui" | "key";

export class SessionLogger {
  private sessionId: number | null = null;
  private start = performance.now();
  private last = performance.now();
  private activeMs = 0;
  private queue: Ev[] = [];
  private timer: number | null = null;
  private closed = false;
  private starting: Promise<void>;
  private lastView = 0;
  private failingSince: number | null = null;
  private failedBatches = 0;
  /** Updated by the editor if the participant name is typed after the image was opened. */
  participant: string;
  /** Called with false when logging has failed for WARN_AFTER_MS, and with true when it recovers. */
  onHealth: (ok: boolean) => void = () => undefined;

  constructor(imageId: number, participant: string, mode: string) {
    this.participant = participant;
    SessionLogger.retryStored();
    this.starting = api
      .startSession(imageId, participant, mode)
      .then((s) => {
        this.sessionId = s.id;
      })
      .catch(() => {
        this.markFailure();
      });
    this.timer = window.setInterval(() => this.flush(), FLUSH_MS);
  }

  /** Re-send event batches of earlier sessions that could not be saved. */
  static retryStored() {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key?.startsWith(PENDING_PREFIX)) continue;
      const sid = Number(key.slice(PENDING_PREFIX.length));
      try {
        const events = JSON.parse(localStorage.getItem(key) ?? "[]");
        api.sendEvents(sid, events).then(() => localStorage.removeItem(key)).catch(() => undefined);
      } catch {
        localStorage.removeItem(key);
      }
    }
  }

  private touch() {
    const now = performance.now();
    const gap = now - this.last;
    if (gap < IDLE_MS) this.activeMs += gap;
    this.last = now;
  }

  private push(type: string, payload: Record<string, unknown>) {
    this.queue.push({ t_ms: Math.round(performance.now() - this.start), type, payload });
  }

  /** A counted interaction. */
  action(kind: ActionKind, name: string, payload: Record<string, unknown> = {}) {
    if (this.closed) return;
    this.touch();
    this.push(`${kind}_action`, { name, ...payload });
  }

  /** A semantic detail event (not counted as an interaction). */
  log(type: string, payload: Record<string, unknown> = {}) {
    if (this.closed) return;
    this.touch();
    this.push(type, payload);
  }

  /** Navigation between images (not counted). */
  nav(name: string) {
    if (this.closed) return;
    this.push("nav", { name });
  }

  /** Zoom/pan/fit: counts as activity for active time, logged at most once per second, not counted. */
  view(name: string) {
    if (this.closed) return;
    this.touch();
    const now = performance.now();
    if (now - this.lastView > VIEW_THROTTLE_MS) {
      this.lastView = now;
      this.push("view", { name });
    }
  }

  private markFailure() {
    const now = performance.now();
    if (this.failingSince === null) this.failingSince = now;
    if (now - this.failingSince > WARN_AFTER_MS) this.onHealth(false);
  }

  private markSuccess() {
    if (this.failingSince !== null) this.onHealth(true);
    this.failingSince = null;
  }

  async flush(): Promise<boolean> {
    if (!this.sessionId) {
      if (this.queue.length) this.markFailure();
      return this.queue.length === 0;
    }
    if (this.queue.length === 0) return true;
    const batch = this.queue.splice(0, this.queue.length);
    try {
      await api.sendEvents(this.sessionId, batch);
      this.markSuccess();
      return true;
    } catch {
      this.queue.unshift(...batch);
      try {
        localStorage.setItem(PENDING_PREFIX + this.sessionId, JSON.stringify(this.queue));
      } catch {
        /* storage full or blocked */
      }
      this.markFailure();
      return false;
    }
  }

  get activeSeconds() {
    return this.activeMs / 1000;
  }

  async end(finalAnnotations: number) {
    if (this.closed) return;
    this.closed = true;
    if (this.timer) window.clearInterval(this.timer);
    await this.starting;
    let ok = false;
    for (let attempt = 0; attempt < 3 && !ok; attempt++) {
      ok = await this.flush();
      if (!ok) await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
    }
    if (ok && this.sessionId) localStorage.removeItem(PENDING_PREFIX + this.sessionId);
    if (!ok) this.failedBatches += 1;
    if (!this.sessionId) return;
    const wall = (performance.now() - this.start) / 1000;
    await api
      .endSession(this.sessionId, this.activeMs / 1000, wall, finalAnnotations, this.participant, this.failedBatches)
      .catch(() => this.onHealth(false));
  }

  /** Best effort when the tab is closed. */
  beacon(finalAnnotations: number) {
    if (this.closed || !this.sessionId) return;
    this.closed = true;
    const wall = (performance.now() - this.start) / 1000;
    if (this.queue.length) {
      navigator.sendBeacon(
        apiUrl(`/api/sessions/${this.sessionId}/events`),
        new Blob([JSON.stringify({ events: this.queue })], { type: "application/json" }),
      );
    }
    navigator.sendBeacon(
      apiUrl(`/api/sessions/${this.sessionId}/end`),
      new Blob(
        [JSON.stringify({ active_seconds: this.activeMs / 1000, wall_seconds: wall, final_annotations: finalAnnotations, participant: this.participant, telemetry_errors: this.failedBatches })],
        { type: "application/json" },
      ),
    );
  }
}
