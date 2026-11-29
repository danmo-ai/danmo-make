export interface GalleryItem {
  path: string;
  name: string;
  width: number;
  height: number;
  duration_seconds: number | null;
  created_at: string;
  title: string;
  prompt: string;
  model: string;
  thumbnail: string;
  mime_type?: string;
  source_task_id?: string;
  source_action?: string | null;
  metadata: Record<string, unknown>;
}

export interface GalleryGroup {
  id: string;
  title: string;
  kind: string;
  asset_count: number;
  preview_assets: GalleryItem[];
  created_at: string;
  updated_at: string;
  metadata: Record<string, unknown>;
}

export interface AssetRow {
  id: string;
  path?: string;
  mime_type?: string;
  metadata?: Record<string, unknown>;
  thumbnail_url?: string;
  duration_seconds?: number | null;
  width?: number;
  height?: number;
  created_at?: string;
  kind?: string;
  source_task_id?: string;
  source_action?: string | null;
  parent_asset_id?: string | null;
  relation_type?: string | null;
}

export interface Task {
  id: string;
  kind: string;
  status: string;
  progress?: number;
  step?: number;
  total?: number;
  priority?: number;
  params?: {
    model?: string;
    title?: string;
    prompt?: string;
    [key: string]: unknown;
  };
  estimated_wait_seconds?: number;
  progressMessage?: string;
  batch_id?: string | null;
  batch_index?: number | null;
  result?: {
    asset_ids?: string[];
    primary_asset_id?: string;
    [key: string]: unknown;
  } | null;
}

export type ImageSeedPolicy = 'increment' | 'fixed' | 'random';

export interface ImageGenerationRecipe {
  schema_version: 1;
  media: 'image';
  action: 'create' | 'upscale';
  model: string;
  version?: string;
  params: Record<string, unknown>;
  title?: string;
  prompt?: string;
  batch_count?: number;
  seed_policy?: ImageSeedPolicy;
}

export interface ImageBatch {
  id: string;
  title: string;
  operation: 'create' | 'upscale';
  status: string;
  progress: number;
  seed_policy: ImageSeedPolicy;
  retry_of?: string | null;
  created_at: string;
  task_count: number;
  total_outputs: number;
  asset_count?: number;
  models: string[];
  counts: {
    queued: number;
    running: number;
    completed: number;
    failed: number;
    cancelled: number;
  };
  can_cancel: boolean;
  can_retry: boolean;
  plan: Record<string, unknown>;
  tasks?: Task[];
  assets?: AssetRow[];
}

export interface QueueState {
  running: Task[];
  queued: Task[];
}

/** One exported OTel span as `GET /api/tasks/:id/trace` returns it. */
export interface TraceSpan {
  span_id: string;
  trace_id: string;
  parent_span_id: string | null;
  task_id: string;
  name: string;
  start_unix_nanos: number;
  end_unix_nanos: number;
  start_ms: number;
  duration_ms: number;
  status: string;
  status_message: string | null;
  attributes: Record<string, unknown>;
  events: TraceSpanEvent[];
}

export interface TraceSpanEvent {
  name: string;
  time_unix_nanos: number;
  attributes: Record<string, unknown>;
}

/** Latest denoise (or other) step tip from live SSE or span `progress` events. */
export interface TraceStepProgress {
  phase: string;
  step: number;
  total: number;
}

export interface TaskTrace {
  task_id: string;
  status: string;
  trace_id: string | null;
  spans: TraceSpan[];
  /** Why `spans` is empty (queued task, tracing disabled, no spans). */
  reason: string | null;
  db: string;
  step_progress?: TraceStepProgress | null;
  progress?: number;
}

export interface ModelConfig {
  name: string | { zh?: string; en?: string };
  description?: string | { zh?: string; en?: string };
  name_en?: string;
  description_en?: string;
  successor?: string;
  distilled_from?: string;
  distilled_variant?: string;
  [key: string]: unknown;
}

export interface VersionConfig {
  name?: string | { zh?: string; en?: string };
  [key: string]: unknown;
}

export interface RegistryData {
  engines?: Record<string, unknown>;
  models?: Record<string, ModelConfig>;
  categories?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface SystemInfo {
  env_ready: boolean;
  platform: string;
  architecture: string;
  memory_gb: number;
  memory_used_gb?: number;
  memory_available_gb?: number;
  mlx_active_gb?: number;
  mlx_peak_gb?: number;
  mlx_memory_limit: number;
  /** Host can run FLUX ControlNet / Fill (MLX today). From GET /api/settings/system. */
  controlnet_runtime_available?: boolean;
  python_version?: string;
  dependencies?: Record<string, string>;
  [key: string]: unknown;
}

export interface SettingsData {
  language?: string;
  [key: string]: unknown;
}

export type PageKey =
  | 'image_create'
  | 'video_create'
  | 'avatar_create'
  | 'audio_create'
  | 'llm_create'
  | 'lora_train'
  | 'task_queue'
  | 'models'
  | 'prompts'
  | 'assistant'
  | 'settings';

export interface LineageNode {
  id: string;
  kind: string;
  file_path: string;
  thumbnail_path: string | null;
  width: number | null;
  height: number | null;
  created_at: string;
  metadata: Record<string, unknown>;
  relation_type: string | null;
  parent: LineageNode | null;
  children: LineageNode[];
}

export type CanvasLayerRole = 'asset' | 'reference' | 'control';

export interface CanvasItemState {
  x: number;
  y: number;
  scale: number;
  visible: boolean;
  zIndex: number;
  /** User or AI note attached to this canvas node (MindCraft-style describe). */
  note?: string;
  /** Session-local display name (does not rename gallery asset). */
  label?: string;
  /** Layer semantics (Invoke-style); default asset nodes. */
  layerRole?: CanvasLayerRole;
}

export interface CanvasOverlayLayer {
  path: string;
  x: number;
  y: number;
  scale: number;
  opacity: number;
  visible: boolean;
}

export type CanvasOverlayKind =
  | 'reference'
  | 'control'
  | 'start_frame'
  | 'tail_frame'
  | 'video_source'
  | 'cover_source';

/** Ephemeral retouch mask preview (not persisted in canvas session). */
export interface CanvasMaskPreviewState {
  dataUrl: string;
  width: number;
  height: number;
}

export type CanvasExtendDirection = 'top' | 'bottom' | 'left' | 'right';

/** Ephemeral extend-outpaint zone preview on canvas (not persisted). */
export interface CanvasExtendPreviewState {
  directions: CanvasExtendDirection[];
  pixels: number;
}

export interface CanvasOverlaysState {
  reference?: CanvasOverlayLayer | null;
  control?: CanvasOverlayLayer | null;
  start_frame?: CanvasOverlayLayer | null;
  tail_frame?: CanvasOverlayLayer | null;
  video_source?: CanvasOverlayLayer | null;
  cover_source?: CanvasOverlayLayer | null;
}

export interface CanvasViewportState {
  zoom: number;
  panX: number;
  panY: number;
}

export interface CanvasStagingState {
  x: number;
  y: number;
  width: number;
  height: number;
  visible: boolean;
}

export interface CanvasEdge {
  from: string;
  to: string;
  relation: string;
}

export interface CanvasComposerSnapshot {
  prompt?: string;
  title?: string;
  model?: string;
  version?: string;
  negative_prompt?: string;
  seed?: string;
  mode?: string;
  /** Image: reference / control asset paths (`asset:…`). */
  reference_path?: string;
  control_path?: string;
  controlnet?: string;
  controlnet_strength?: string;
  /** Video: animate / upscale source paths. */
  start_image_path?: string;
  tail_image_path?: string;
  source_video_path?: string;
  /** Extra reference images (image EditPlus / multi-ref edit paths). */
  reference_image_paths?: string[];
  /** Audio: cover source asset path. */
  cover_source_path?: string;
  /** Audio: complete composer state as JSON. */
  audio_params?: string;
  /** Image extend drawer: JSON array of direction strings. */
  extend_directions?: string;
  /** Image extend drawer: pixel padding per side. */
  extend_pixels?: string;
  /** Image editor drawer mode when last persisted. */
  editor_mode?: string;
  /** Asset path under edit in drawer (`asset:…`). */
  edit_asset_path?: string;
  retouch_model_version?: string;
  extend_model_version?: string;
  upscale_model_version?: string;
  upscale_scale?: string;
  upscale_denoise?: string;
  /** Fill retouch/extend: steps independent from text-to-image composer. */
  fill_edit_steps?: string;
  fill_edit_guidance?: string;
}


export interface CanvasSessionState {
  items: Record<string, CanvasItemState>;
  /**
   * Shelf (架上): asset paths (`asset:…`) that belong to this session but are not
   * freeform board nodes. Orphans / library membership live here.
   */
  shelf?: string[];
  viewport: CanvasViewportState;
  staging: CanvasStagingState;
  active_asset_path: string;
  overlays?: CanvasOverlaysState;
  /** Cached lineage edges among session nodes (DB is authoritative). */
  edges?: CanvasEdge[];
  composer_snapshot?: CanvasComposerSnapshot | null;
}

export interface CanvasSessionSummary {
  id: string;
  media: string;
  title: string;
  item_count: number;
  /** First N asset ids from session items (list summaries only). */
  preview_asset_ids?: string[];
  created_at: string;
  updated_at: string;
}

export interface CanvasSessionDetail {
  id: string;
  media: string;
  title: string;
  state: CanvasSessionState;
  created_at: string;
  updated_at: string;
}