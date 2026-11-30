export interface Label {
  id: number;
  name: string;
  color: string;
  prompt: string;
}

export interface Project {
  id: number;
  name: string;
  description: string;
  created_at: string;
  suggest_model: string;
  active_model_version_id: number | null;
  labels: Label[];
  image_count?: number;
  done_count?: number;
  annotation_count?: number;
}

export type ImageStatus = "unlabeled" | "in_progress" | "done";

export interface ImageInfo {
  id: number;
  project_id: number;
  file_name: string;
  width: number;
  height: number;
  status: ImageStatus;
  uncertainty: number | null;
  annotation_count: number;
  pending_count: number;
}

export type AnnStatus = "accepted" | "pending" | "rejected";

export interface Annotation {
  id: number;
  image_id: number;
  label_id: number;
  segmentation: number[][];
  bbox: number[];
  area: number;
  kind: "polygon" | "box";
  source: string;
  score: number | null;
  status: AnnStatus;
  edited: boolean;
}

export interface Job {
  id: number;
  project_id: number;
  type: string;
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  message: string;
  result: Record<string, unknown>;
  created_at: string;
  finished_at: string | null;
}

export interface ModelVersion {
  id: number;
  version: number;
  status: string;
  label_ids: number[];
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  created_at: string;
  finished_at: string | null;
}

export interface ModelStatus {
  device: string;
  default_threshold?: number;
  thresholds?: Record<string, number>;
  study_mode?: boolean;
  study_one_click?: boolean;
  models: Record<string, { enabled: boolean; loaded: boolean; error: string | null; note: string }>;
}

export interface Neighbors {
  prev: number | null;
  next: number | null;
  next_todo: number | null;
  position: number;
  total: number;
}

export type Tool = "select" | "polygon" | "box" | "sam" | "brush" | "pan";
export type StudyMode = "assisted" | "manual";
