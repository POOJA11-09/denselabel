import { apiUrl } from "./base";
import type { Annotation, ImageInfo, Job, Label, ModelStatus, ModelVersion, Neighbors, Project } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(method: string, url: string, body?: unknown, isForm = false): Promise<T> {
  const init: RequestInit = { method };
  if (body !== undefined) {
    if (isForm) init.body = body as FormData;
    else {
      init.body = JSON.stringify(body);
      init.headers = { "Content-Type": "application/json" };
    }
  }
  const res = await fetch(apiUrl(url), init);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const data = await res.json();
      msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

const get = <T,>(u: string) => request<T>("GET", u);
const post = <T,>(u: string, b?: unknown) => request<T>("POST", u, b ?? {});
const patch = <T,>(u: string, b: unknown) => request<T>("PATCH", u, b);
const del = (u: string) => request<void>("DELETE", u);

export const api = {
  // projects
  projects: () => get<Project[]>("/api/projects"),
  project: (id: number) => get<Project>(`/api/projects/${id}`),
  createProject: (name: string, description: string, labels: Partial<Label>[]) =>
    post<Project>("/api/projects", { name, description, labels }),
  updateProject: (id: number, data: Partial<Project>) => patch<Project>(`/api/projects/${id}`, data),
  deleteProject: (id: number) => del(`/api/projects/${id}`),
  cloneProject: (id: number, name: string) => post<Project>(`/api/projects/${id}/clone?name=${encodeURIComponent(name)}`),
  addLabel: (pid: number, l: Partial<Label>) => post<Label>(`/api/projects/${pid}/labels`, l),
  updateLabel: (pid: number, l: Label) => patch<Label>(`/api/projects/${pid}/labels/${l.id}`, l),
  deleteLabel: (pid: number, lid: number) => del(`/api/projects/${pid}/labels/${lid}`),

  // images
  images: (pid: number, order = "id") => get<ImageInfo[]>(`/api/projects/${pid}/images?order=${order}`),
  image: (id: number) => get<ImageInfo>(`/api/images/${id}`),
  upload: (pid: number, files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f, f.name));
    return request<ImageInfo[]>("POST", `/api/projects/${pid}/images`, fd, true);
  },
  setImageStatus: (id: number, status: string) => patch<ImageInfo>(`/api/images/${id}`, { status }),
  deleteImage: (id: number) => del(`/api/images/${id}`),
  neighbors: (id: number, order = "id") => get<Neighbors>(`/api/images/${id}/neighbors?order=${order}`),
  imageUrl: (id: number) => apiUrl(`/api/images/${id}/file`),
  thumbUrl: (id: number) => apiUrl(`/api/images/${id}/thumb`),

  // annotations
  annotations: (imageId: number) => get<Annotation[]>(`/api/images/${imageId}/annotations`),
  createAnnotation: (imageId: number, data: Partial<Annotation>) => post<Annotation>(`/api/images/${imageId}/annotations`, data),
  updateAnnotation: (id: number, data: Partial<Annotation>) => patch<Annotation>(`/api/annotations/${id}`, data),
  deleteAnnotation: (id: number) => del(`/api/annotations/${id}`),
  restoreAnnotation: (id: number, status: string) => post<Annotation>(`/api/annotations/${id}/restore?status=${status}`),
  bulkStatus: (ids: number[], status: string, reason: "user" | "below_threshold" = "user") =>
    post<Annotation[]>(`/api/annotations/bulk-status`, { annotation_ids: ids, status, reason }),
  saveMask: (imageId: number, labelId: number, png: string, annotationId?: number) =>
    post<Annotation>(
      `/api/images/${imageId}/mask?label_id=${labelId}${annotationId ? `&annotation_id=${annotationId}` : ""}`,
      { png_base64: png },
    ),

  // AI
  aiStatus: () => get<ModelStatus>("/api/ai/status"),
  warmup: () => post<Record<string, string>>("/api/ai/warmup"),
  suggest: (imageId: number, body: { model?: string | null; threshold?: number; label_ids?: number[] }) =>
    post<{ model: string; created: Annotation[]; latency_ms: number }>(`/api/images/${imageId}/suggest`, body),
  prepare: (imageId: number) => post<{ latency_ms: number }>(`/api/images/${imageId}/prepare`),
  segment: (
    imageId: number,
    body: { label_id: number; points: { x: number; y: number; positive: boolean }[]; box?: number[] | null; annotation_id?: number | null; preview?: boolean },
  ) =>
    post<{ segmentation: number[][]; bbox: number[]; score: number; latency_ms: number; annotation: Annotation | null }>(
      `/api/images/${imageId}/segment`,
      body,
    ),

  // jobs & models
  suggestAll: (pid: number, model?: string) => post<Job>(`/api/projects/${pid}/jobs/suggest-all${model ? `?model=${model}` : ""}`),
  scoreImages: (pid: number) => post<Job>(`/api/projects/${pid}/jobs/score`),
  jobs: (pid: number) => get<Job[]>(`/api/projects/${pid}/jobs`),
  compareModels: (pid: number, maxImages = 20) => post<Job>(`/api/projects/${pid}/jobs/compare-models?max_images=${maxImages}`),
  train: (pid: number, body: { epochs: number; lr: number; batch_size: number; val_fraction: number }) =>
    post<Job>(`/api/projects/${pid}/train`, body),
  models: (pid: number) => get<ModelVersion[]>(`/api/projects/${pid}/models`),

  // telemetry
  startSession: (image_id: number, participant: string, mode: string) =>
    post<{ id: number }>("/api/sessions", { image_id, participant, mode }),
  sendEvents: (sid: number, events: { t_ms: number; type: string; payload: Record<string, unknown> }[]) =>
    post<void>(`/api/sessions/${sid}/events`, { events }),
  endSession: (sid: number, active_seconds: number, wall_seconds: number, final_annotations: number, participant: string, telemetry_errors = 0) =>
    post(`/api/sessions/${sid}/end`, { active_seconds, wall_seconds, final_annotations, participant, telemetry_errors }),
  stats: (pid: number) => get<Record<string, any>>(`/api/projects/${pid}/stats`),
};
