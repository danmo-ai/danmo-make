import axios from 'axios';
import type {
  AssetRow,
  CanvasSessionDetail,
  CanvasSessionState,
  CanvasSessionSummary,
  GalleryGroup,
  GalleryItem,
  ImageBatch,
  ImageGenerationRecipe,
  QueueState,
  RegistryData,
  SettingsData,
  SystemInfo,
  TaskTrace,
} from '@/types';
import { DQ_STORAGE, getItem } from '@/utils/storage';

const API_BASE = '';

/** Default REST timeout; generation/training use task SSE — not this client. */
const DEFAULT_REQUEST_TIMEOUT_MS = 30_000;
/** Dataset uploads and other bulk jobs can run many minutes. */
const LONG_REQUEST_TIMEOUT_MS = 600_000;
/** Product LLM features (prompt enhance, assistant tasks) — includes cold model load. */
const LLM_REQUEST_TIMEOUT_MS = 180_000;


const client = axios.create({
  baseURL: API_BASE,
  timeout: DEFAULT_REQUEST_TIMEOUT_MS,
  paramsSerializer: (params) => {
    const searchParams = new URLSearchParams();
    for (const [key, value] of Object.entries(params)) {
      if (value === undefined || value === null) continue;
      if (Array.isArray(value)) {
        value.forEach((v) => searchParams.append(key, String(v)));
      } else {
        searchParams.append(key, String(value));
      }
    }
    return searchParams.toString();
  },
});

client.interceptors.response.use(
  (response) => response,
  (error) => {
    const data = error?.response?.data;
    const detail = data && typeof data === 'object' ? data.detail : data;
    if (typeof detail === 'string' && detail.trim()) {
      error.message = detail.trim();
    }
    return Promise.reject(error);
  },
);

client.interceptors.request.use((config) => {
  const lang = getItem(DQ_STORAGE.LANG) || 'zh';
  config.headers = config.headers ?? {};
  config.headers['Accept-Language'] = lang;
  const apiKey = (getItem(DQ_STORAGE.HTTP_API_KEY) || '').trim();
  if (apiKey && !config.headers.Authorization && !config.headers['X-API-Key']) {
    config.headers.Authorization = `Bearer ${apiKey}`;
  }
  return config;
});

/** Append ``api_key`` for EventSource (cannot set Authorization headers). */
export function withAccessApiKey(url: string): string {
  const apiKey = (getItem(DQ_STORAGE.HTTP_API_KEY) || '').trim();
  if (!apiKey) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}api_key=${encodeURIComponent(apiKey)}`;
}

/** Task id from media submit 202 body `{ task: { id, ... } }` (legacy flat `{ id }` tolerated). */
export function taskIdFromSubmitResponse(res: unknown): string {
  if (res == null || typeof res !== 'object') return '';
  const top = res as Record<string, unknown>;
  const task = top.task;
  if (task != null && typeof task === 'object') {
    const nested = (task as Record<string, unknown>).id;
    if (nested != null && String(nested).trim() !== '') {
      return String(nested);
    }
  }
  const direct = top.id;
  if (direct != null && String(direct).trim() !== '') {
    return String(direct);
  }
  return '';
}


export function assetRowToGalleryItem(a: AssetRow): GalleryItem {
  const aid = a.id;
  const meta = { ...(a.metadata || {}) };
  const rawPath = String(a.path || '');
  const base = rawPath.split(/[/\\]/).filter(Boolean).pop() || aid;
  const thumb = a.thumbnail_url || `${API_BASE}/api/assets/${aid}/thumbnail`;
  const durRaw = a.duration_seconds != null ? a.duration_seconds : (meta.duration_seconds as number | undefined);
  const duration_seconds =
    durRaw != null && Number.isFinite(Number(durRaw)) ? Number(durRaw) : null;
  return {
    path: `asset:${aid}`,
    name: base,
    width: Number(a.width || meta.width || 0),
    height: Number(a.height || meta.height || 0),
    duration_seconds,
    created_at: String(a.created_at || ''),
    title: String(meta.title || ''),
    prompt: String(meta.prompt || ''),
    model: String(meta.model || ''),
    thumbnail: thumb,
    source_task_id: String(a.source_task_id || meta.source_task_id || ''),
    source_action: a.source_action ?? (meta.source_action as string | null | undefined) ?? null,
    metadata: {
      ...meta,
      ...(duration_seconds != null ? { duration_seconds } : {}),
      asset_kind:
        a.kind != null && String(a.kind).trim() !== '' ? String(a.kind) : 'image',
      ...(a.parent_asset_id ? { parent_asset_id: a.parent_asset_id } : {}),
      ...(a.relation_type ? { relation_type: a.relation_type } : {}),
    },
  };
}

export const api = {
  gallery: {
    async listImages(limit = 40, offset = 0, options: Record<string, unknown> = {}): Promise<GalleryItem[]> {
      const lim = Number(limit) || 40;
      const off = Number(offset) || 0;
      const params = { limit: lim, offset: off, exclude_upload_refs: true, ...options };
      const data = await api.gen.listAssets(null, lim, off, params);
      const rows = (data.items || []).map(assetRowToGalleryItem);
      return rows;
    },

    getImageUrl(path: string): string {
      if (!path.startsWith('asset:')) {
        throw new Error('expected asset:id');
      }
      const id = path.slice('asset:'.length);
      return `${API_BASE}/api/assets/${id}/file`;
    },

    async updateAsset(id: string, body: Record<string, unknown>): Promise<AssetRow> {
      const response = await client.patch(`/api/assets/${encodeURIComponent(id)}`, body);
      return response.data;
    },

    async deleteImage(path: string): Promise<unknown> {
      if (!path.startsWith('asset:')) {
        throw new Error('expected asset:id');
      }
      const id = path.slice('asset:'.length);
      return api.gen.deleteAsset(id);
    },

    async batchDeleteImages(paths: string[]): Promise<unknown> {
      const ids = paths
        .filter((p) => p.startsWith('asset:'))
        .map((p) => p.slice('asset:'.length));
      return api.gen.batchDeleteAssets(ids);
    },

    async uploadImage(file: File): Promise<unknown> {
      const formData = new FormData();
      formData.append('file', file);
      const response = await client.post('/api/gallery/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      return response.data;
    },

    async listGroups(
      kind: 'image' | 'video' | 'audio' | null = null,
      limit = 100,
      offset = 0,
    ): Promise<GalleryGroup[]> {
      const params: Record<string, unknown> = { limit, offset };
      if (kind) params.kind = kind;
      const response = await client.get('/api/assets/groups', { params });
      const rows = (response.data.items || []).map((g: Record<string, unknown>) => ({
        id: String(g.id || ''),
        title: String(g.title || ''),
        kind: String(g.kind || 'mixed'),
        asset_count: Number(g.asset_count || 0),
        preview_assets: ((g.preview_assets as unknown[]) || []).map((a) => assetRowToGalleryItem(a as AssetRow)),
        created_at: String(g.created_at || ''),
        updated_at: String(g.updated_at || ''),
        metadata: (g.metadata as Record<string, unknown>) || {},
      }));
      return rows;
    },

    groupFileUrl(groupId: string): string {
      return `${API_BASE}/api/assets/groups/${encodeURIComponent(groupId)}`;
    },
  },

  adapters: {
    async list(forModel?: string): Promise<unknown> {
      const params = forModel ? { for_model: forModel } : {};
      const response = await client.get('/api/adapters', { params });
      return response.data;
    },
  },

  models: {
    async list(params: Record<string, unknown> = {}): Promise<unknown> {
      const response = await client.get('/api/models', { params });
      return response.data;
    },

    async install(modelId: string, body: Record<string, unknown> = {}): Promise<unknown> {
      const response = await client.post(
        `/api/models/${encodeURIComponent(modelId)}/install`,
        body
      );
      return response.data;
    },

    async deleteVersion(modelId: string, versionKey: string): Promise<unknown> {
      const response = await client.delete(
        `/api/models/${encodeURIComponent(modelId)}/versions/${encodeURIComponent(versionKey)}`
      );
      return response.data;
    },

    async installBatch(
      modelIds: string[],
      items?: Array<{ model_id: string; version_key?: string }>,
    ): Promise<unknown> {
      const body = items && items.length > 0
        ? { items: items.map((row) => ({ model_id: row.model_id, version: row.version_key })) }
        : { model_ids: modelIds };
      const response = await client.post('/api/models/install-batch', body);
      return response.data;
    },
  },

  setup: {
    async getRecommendations(): Promise<unknown> {
      const response = await client.get('/api/setup/recommendations');
      return response.data;
    },
  },

  download: {
    async startDownload(url: string, targetName: string, type = 'model'): Promise<unknown> {
      const response = await client.post('/api/download/start', {
        url,
        target_name: targetName,
        type,
      });
      return response.data;
    },

    async listDownloads(): Promise<unknown> {
      const response = await client.get('/api/download/tasks');
      return response.data;
    },

    async cancel(taskId: string): Promise<void> {
      await client.post(`/api/download/cancel/${encodeURIComponent(taskId)}`);
    },

    async delete(taskId: string): Promise<void> {
      await client.delete(`/api/download/tasks/${encodeURIComponent(taskId)}`);
    },

    async resume(taskId: string): Promise<unknown> {
      const response = await client.post(
        `/api/download/resume/${encodeURIComponent(taskId)}`
      );
      return response.data;
    },

    async searchLoras(params: Record<string, unknown>): Promise<unknown> {
      const response = await client.get('/api/download/lora/search', { params });
      return response.data;
    },

    async listLoraBaseModels(): Promise<unknown> {
      const response = await client.get('/api/download/lora/base-models');
      return response.data;
    },

    async startLoraHubDownload(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/download/lora/hub', body);
      return response.data;
    },

    async startLoraDownload(url: string, filename: string): Promise<unknown> {
      const response = await client.post('/api/download/lora', { url, filename });
      return response.data;
    },

    installProgressStreamUrl(taskId: string): string {
      return withAccessApiKey(
        `${API_BASE}/api/download/progress/${encodeURIComponent(taskId)}/stream`,
      );
    },
  },

  tasks: {
    logStreamUrl(taskId: string): string {
      return withAccessApiKey(
        `${API_BASE}/api/tasks/${encodeURIComponent(taskId)}/stream`,
      );
    },

    /** Denoise step preview (work_dir PNG); polled by create view — not SSE. */
    previewUrl(taskId: string): string {
      return withAccessApiKey(
        `${API_BASE}/api/tasks/${encodeURIComponent(taskId)}/preview`,
      );
    },

    async fetchGraph(taskId: string): Promise<Record<string, unknown>> {
      const response = await client.get(`/api/tasks/${encodeURIComponent(taskId)}/graph`);
      return response.data;
    },

    /** OTel spans recorded for this task; empty with a `reason` when untraced. */
    async fetchTrace(taskId: string): Promise<TaskTrace> {
      const response = await client.get(`/api/tasks/${encodeURIComponent(taskId)}/trace`);
      return response.data as TaskTrace;
    },

    async diagnose(taskId: string, body?: { locale?: string }): Promise<{ summary: string }> {
      const response = await client.post(
        `/api/tasks/${encodeURIComponent(taskId)}/diagnose`,
        body ?? {},
      );
      return response.data;
    },
  },

  settings: {
    async getSettings(): Promise<SettingsData> {
      const response = await client.get('/api/settings');
      return response.data;
    },

    async updateSettings(settings: SettingsData): Promise<{ success?: boolean; restart_required?: boolean }> {
      const response = await client.put('/api/settings', settings);
      return response.data;
    },

    async createAccessKey(kind: 'http' | 'mcp'): Promise<{
      success: boolean;
      kind: string;
      key: string;
      hint: string;
      message?: string;
    }> {
      const response = await client.post('/api/settings/access-keys', { kind });
      return response.data;
    },

    async revokeAccessKey(kind: 'http' | 'mcp'): Promise<{ success: boolean; kind: string }> {
      const response = await client.delete(`/api/settings/access-keys/${kind}`);
      return response.data;
    },

    async getWorkspacePaths(): Promise<Record<string, string>> {
      const response = await client.get('/api/settings/workspace-paths');
      return response.data;
    },

    async getWorkspaceStatus(): Promise<{
      configured: boolean;
      effective_root: string;
      bootstrap_root: string;
      control_plane?: string;
    }> {
      const response = await client.get('/api/settings/workspace-status');
      return response.data;
    },

    async applyWorkspace(path: string): Promise<{
      success: boolean;
      restart_required: boolean;
      workspace?: string;
    }> {
      const response = await client.post('/api/settings/apply-workspace', { path });
      return response.data;
    },

    async pickWorkspaceDirectory(): Promise<{ path: string }> {
      const response = await client.post('/api/settings/pick-workspace-directory');
      return response.data;
    },

    async restoreConfigDefaults(files?: string[]): Promise<{
      success: boolean;
      restored: string[];
      restart_required: boolean;
    }> {
      const body = files && files.length > 0 ? { files } : {};
      const response = await client.post('/api/settings/restore-config-defaults', body);
      return response.data;
    },

    async listModels(): Promise<unknown> {
      const response = await client.get('/api/settings/models');
      return response.data;
    },

    async listLoras(): Promise<unknown> {
      const response = await client.get('/api/settings/loras');
      return response.data;
    },

    async refreshModels(): Promise<unknown> {
      const response = await client.post('/api/settings/refresh');
      return response.data;
    },

    async getSystemInfo(): Promise<SystemInfo> {
      const response = await client.get('/api/settings/system');
      return response.data;
    },

    async installEnvironment(): Promise<unknown> {
      const response = await client.post('/api/settings/install');
      return response.data;
    },

    async getModelRegistry(): Promise<unknown> {
      const response = await client.get('/api/settings/registry');
      return response.data;
    },

    async getModelsStatus(): Promise<unknown> {
      const response = await client.get('/api/settings/models/status');
      return response.data;
    },

    async getModelsDetailedStatus(): Promise<unknown> {
      const response = await client.get('/api/settings/models/status/detailed');
      return response.data;
    },

    async getDiskSpace(): Promise<unknown> {
      const response = await client.get('/api/settings/disk-space');
      return response.data;
    },

    async getCompatibleLoras(modelName: string): Promise<unknown> {
      const response = await client.get(`/api/settings/loras/compatible/${modelName}`);
      return response.data;
    },

    async getCompatibleControlNets(
      modelName: string,
      scope?: 'create' | 'retouch' | 'extend',
    ): Promise<unknown> {
      const response = await client.get(`/api/settings/controlnets/compatible/${modelName}`, {
        params: scope ? { scope } : undefined,
      });
      return response.data;
    },

    async updateModelParameters(modelName: string, parameters: Record<string, unknown>): Promise<unknown> {
      const response = await client.post(`/api/settings/models/${modelName}/parameters`, parameters);
      return response.data;
    },

    async getSystemMonitor(): Promise<unknown> {
      const response = await client.get('/api/settings/system/monitor');
      return response.data;
    },

    async getPresets(): Promise<unknown> {
      const response = await client.get('/api/settings/presets');
      return response.data;
    },

    async savePreset(name: string, preset: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/settings/presets', { name, preset });
      return response.data;
    },

    async deletePreset(name: string): Promise<unknown> {
      const response = await client.delete(`/api/settings/presets/${encodeURIComponent(name)}`);
      return response.data;
    },

    async getGenerationRecipes(): Promise<Record<string, ImageGenerationRecipe>> {
      const response = await client.get('/api/settings/generation-recipes');
      return response.data as Record<string, ImageGenerationRecipe>;
    },

    async saveGenerationRecipe(name: string, recipe: ImageGenerationRecipe): Promise<Record<string, ImageGenerationRecipe>> {
      const response = await client.post('/api/settings/generation-recipes', { name, recipe });
      return response.data as Record<string, ImageGenerationRecipe>;
    },

    async deleteGenerationRecipe(name: string): Promise<unknown> {
      const response = await client.delete(`/api/settings/generation-recipes/${encodeURIComponent(name)}`);
      return response.data;
    },
  },

  gen: {
    async uploadAsset(
      file: File,
      options: { ephemeral?: boolean; purpose?: string } = {},
    ): Promise<unknown> {
      const fd = new FormData();
      fd.append('file', file);
      const params: Record<string, string | boolean> = {};
      if (options.ephemeral) params.ephemeral = true;
      if (options.purpose) params.purpose = options.purpose;
      const response = await client.post('/api/assets', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
        params,
      });
      return response.data;
    },

    async listAssets(
      kind: string | null,
      limit = 100,
      offset = 0,
      options: Record<string, unknown> = {}
    ): Promise<{ items: AssetRow[]; total?: number }> {
      const params: Record<string, unknown> = { limit, offset, ...options };
      if (kind != null && kind !== '') params.kind = kind;
      const response = await client.get('/api/assets', { params });
      return response.data;
    },

    async deleteAsset(assetId: string): Promise<unknown> {
      const response = await client.delete(`/api/assets/${encodeURIComponent(assetId)}`);
      return response.data;
    },

    async batchDeleteAssets(assetIds: string[]): Promise<unknown> {
      const response = await client.post('/api/assets/batch-delete', {
        asset_ids: assetIds,
      });
      return response.data;
    },

    async setAssetFavorite(assetId: string, favorite: boolean): Promise<AssetRow> {
      const response = await client.patch(`/api/assets/${encodeURIComponent(assetId)}`, { favorite });
      return response.data as AssetRow;
    },

    async exportAssets(options: { assetIds?: string[]; batchId?: string }): Promise<Blob> {
      const response = await client.post('/api/assets/export', {
        asset_ids: options.assetIds,
        batch_id: options.batchId,
      }, { responseType: 'blob', timeout: LONG_REQUEST_TIMEOUT_MS });
      return response.data as Blob;
    },

    async reconcileAssets(dryRun = true): Promise<unknown> {
      const response = await client.post('/api/assets/reconcile', {
        dry_run: dryRun,
      });
      return response.data;
    },

    async urlToBlob(url: string): Promise<Blob> {
      if (!url.trim()) {
        throw new Error('urlToBlob: expected non-empty string');
      }
      const u = url.trim();
      if (u.startsWith('blob:') || u.startsWith('data:')) {
        const r = await fetch(u);
        return r.blob();
      }
      const response = await client.get(u, { responseType: 'blob' });
      return response.data as Blob;
    },

    async getAssetLineage(assetId: string): Promise<unknown> {
      const response = await client.get(`/api/assets/${encodeURIComponent(assetId)}/lineage`);
      return response.data;
    },

    async createImageGeneration(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/images/generations', body);
      return response.data;
    },

    async createImageEdit(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/images/edits', body);
      return response.data;
    },

    async createImageUpscale(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/images/upscales', body);
      return response.data;
    },

    async createImageBatch(body: Record<string, unknown>): Promise<ImageBatch> {
      const response = await client.post('/api/images/batches', body);
      return response.data as ImageBatch;
    },

    async listImageBatches(limit = 100, offset = 0): Promise<ImageBatch[]> {
      const response = await client.get('/api/images/batches', { params: { limit, offset } });
      return (response.data.items || []) as ImageBatch[];
    },

    async getImageBatch(batchId: string): Promise<ImageBatch> {
      const response = await client.get(`/api/images/batches/${encodeURIComponent(batchId)}`);
      return response.data as ImageBatch;
    },

    async cancelImageBatch(batchId: string): Promise<{ batch: ImageBatch }> {
      const response = await client.post(`/api/images/batches/${encodeURIComponent(batchId)}/cancel`);
      return response.data as { batch: ImageBatch };
    },

    async retryImageBatch(batchId: string): Promise<ImageBatch> {
      const response = await client.post(`/api/images/batches/${encodeURIComponent(batchId)}/retry`);
      return response.data as ImageBatch;
    },

    async createVideoGeneration(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/videos/generations', body);
      return response.data;
    },

    async createVideoEdit(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/videos/edits', body);
      return response.data;
    },

    async createVideoAvatar(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/videos/avatars', body);
      return response.data;
    },

    async createVideoAvatarScript(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/videos/avatars/script', body);
      return response.data;
    },

    async createVideoUpscale(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/videos/upscales', body);
      return response.data;
    },

    async getMediaTask(taskId: string): Promise<unknown> {
      const response = await client.get(`/api/tasks/${taskId}`);
      return response.data;
    },

    async listMediaTasks({
      limit = 100,
      offset = 0,
      kind,
      status,
      since,
    }: {
      limit?: number;
      offset?: number;
      kind?: string;
      status?: string;
      since?: string;
    } = {}): Promise<unknown> {
      const params = new URLSearchParams();
      params.set('limit', String(limit));
      params.set('offset', String(offset));
      if (kind != null && kind !== '') params.set('kind', kind);
      if (status != null && status !== '') params.set('status', status);
      if (since != null && since !== '') params.set('since', since);
      const response = await client.get(`/api/tasks?${params.toString()}`);
      return response.data;
    },

    async getMediaTaskLogs(
      taskId: string,
      { offset = 0, limit = 500 }: { offset?: number; limit?: number } = {}
    ): Promise<unknown> {
      const params = new URLSearchParams();
      params.set('offset', String(offset));
      params.set('limit', String(limit));
      const response = await client.get(
        `/api/tasks/${encodeURIComponent(taskId)}/logs?${params.toString()}`
      );
      return response.data;
    },

    async patchMediaTaskPriority(taskId: string, body: { priority: string }): Promise<unknown> {
      const response = await client.patch(
        `/api/tasks/${encodeURIComponent(taskId)}`,
        body
      );
      return response.data;
    },

    async cancelMediaTask(taskId: string): Promise<{ ok?: boolean }> {
      const response = await client.delete(`/api/tasks/${encodeURIComponent(taskId)}`);
      return response.data;
    },

    /** Delete a finished task (row, logs, spans); cancel queued/running first. */
    async purgeMediaTask(taskId: string): Promise<{ ok?: boolean; spans_removed?: number }> {
      const response = await client.post(`/api/tasks/${encodeURIComponent(taskId)}/purge`);
      return response.data;
    },

    async getQueue(): Promise<QueueState> {
      const response = await client.get('/api/queue');
      return response.data;
    },

    streamMediaTask(
      taskId: string,
      callbacks: {
        onLog?: (data: unknown) => void;
        onStatus?: (data: unknown) => void;
        onDone?: (data: unknown) => void;
        onError?: (event: Event) => void;
        onProgress?: (data: unknown) => void;
        onResult?: (data: unknown) => void;
        onTrace?: (data: unknown) => void;
      }
    ): EventSource {
      const url = api.tasks.logStreamUrl(taskId);
      const eventSource = new EventSource(url);

      eventSource.addEventListener('log', (event) => {
        const data = JSON.parse(event.data);
        callbacks.onLog?.(data);
      });

      eventSource.addEventListener('trace', (event) => {
        const data = JSON.parse(event.data);
        callbacks.onTrace?.(data);
      });

      eventSource.addEventListener('progress', (event) => {
        const data = JSON.parse(event.data);
        callbacks.onProgress?.(data);
        if (!callbacks.onProgress && callbacks.onStatus) {
          callbacks.onStatus?.({
            status: 'running',
            progress: data.progress,
            step: data.step,
            total: data.total,
            eta_seconds: data.eta_seconds,
          });
        }
      });

      eventSource.addEventListener('status', (event) => {
        const data = JSON.parse(event.data);
        callbacks.onStatus?.(data);
      });

      eventSource.addEventListener('result', (event) => {
        const data = JSON.parse(event.data);
        callbacks.onResult?.(data);
      });

      eventSource.addEventListener('done', (event) => {
        const data = JSON.parse(event.data);
        callbacks.onDone?.(data);
        eventSource.close();
      });

      eventSource.addEventListener('error', (event) => {
        callbacks.onError?.(event);
        eventSource.close();
      });

      return eventSource;
    },

    async enhancePrompt(body: {
      prompt: string;
      style_positive?: string;
      style_negative?: string;
      target_action?: string;
      model_id?: string;
    }): Promise<{ enhanced_prompt: string }> {
      const response = await client.post('/api/chat/enhance-prompt', body, {
        timeout: LLM_REQUEST_TIMEOUT_MS,
      });
      return response.data;
    },

    /** Product assistant tasks — not an OpenAI chat proxy. */
    async assistantRun(body: {
      kind: 'lyrics' | 'image_to_prompt' | 'analyze_reference' | 'canvas_describe';
      prompt?: string;
      style?: string;
      style_positive?: string;
      question?: string;
      asset_id?: string;
      locale?: string;
      video?: boolean;
      prefer_vision?: boolean;
    }): Promise<{ text: string; vision_used?: boolean }> {
      const response = await client.post('/api/assistant/run', body, {
        timeout: LLM_REQUEST_TIMEOUT_MS,
      });
      return response.data;
    },

    async getLlmModelInfo(): Promise<{
      model_id: string;
      name: string | { zh?: string; en?: string };
      available: boolean;
    }> {
      const response = await client.get('/v1/llm/model');
      return response.data;
    },

    async getVisionModelInfo(): Promise<{
      model_id: string;
      name: string | { zh?: string; en?: string };
      available: boolean;
      mlx_vlm_installed?: boolean;
    }> {
      const response = await client.get('/v1/vision/model');
      return response.data;
    },
  },

  registry: {
    async getFull(): Promise<RegistryData> {
      const response = await client.get('/api/registry');
      return response.data;
    },
  },

  system: {
    async health(): Promise<unknown> {
      const response = await client.get('/api/system/health');
      return response.data;
    },

    async metrics(): Promise<unknown> {
      const response = await client.get('/api/system/metrics');
      return response.data;
    },

    async getCacheStatus(): Promise<unknown> {
      const response = await client.get('/api/system/cache');
      return response.data;
    },
  },

  canvas: {
    async listSessions(media = 'image', limit = 50): Promise<CanvasSessionSummary[]> {
      const response = await client.get('/api/canvas/sessions', { params: { media, limit } });
      return (response.data?.items || []) as CanvasSessionSummary[];
    },

    async getSession(sessionId: string): Promise<CanvasSessionDetail> {
      const response = await client.get(`/api/canvas/sessions/${encodeURIComponent(sessionId)}`);
      return response.data as CanvasSessionDetail;
    },

    async createSession(
      payload: { media?: string; title?: string; state?: CanvasSessionState } = {}
    ): Promise<CanvasSessionDetail> {
      const response = await client.post('/api/canvas/sessions', payload);
      return response.data as CanvasSessionDetail;
    },

    async updateSession(
      sessionId: string,
      payload: { title?: string; state?: CanvasSessionState }
    ): Promise<CanvasSessionDetail> {
      const response = await client.put(
        `/api/canvas/sessions/${encodeURIComponent(sessionId)}`,
        payload
      );
      return response.data as CanvasSessionDetail;
    },

    async deleteSession(sessionId: string): Promise<void> {
      await client.delete(`/api/canvas/sessions/${encodeURIComponent(sessionId)}`);
    },

    /** Adopt gallery assets not on any canvas into the default session (image|video|audio). */
    async adoptOrphans(
      media: string = 'image',
    ): Promise<{ default_session_id: string; adopted_count: number }> {
      const response = await client.post('/api/canvas/sessions/adopt-orphans', { media });
      return response.data as { default_session_id: string; adopted_count: number };
    },
  },


  loras: {
    async listDatasets(): Promise<unknown> {
      const response = await client.get('/api/loras/datasets');
      return response.data;
    },

    async createDataset(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/loras/datasets', body);
      return response.data;
    },

    async getDataset(id: string): Promise<unknown> {
      const response = await client.get(`/api/loras/datasets/${encodeURIComponent(id)}`);
      return response.data;
    },

    async datasetHealth(id: string, resolution?: [number, number]): Promise<unknown> {
      const response = await client.get(`/api/loras/datasets/${encodeURIComponent(id)}/health`, {
        params: resolution ? { width: resolution[0], height: resolution[1] } : undefined,
        timeout: 120_000,
      });
      return response.data;
    },

    async datasetHealthVlm(
      id: string,
      opts?: { maxSamples?: number; auditKind?: 'concept' | 'style'; resolution?: [number, number] }
    ): Promise<unknown> {
      const response = await client.post(
        `/api/loras/datasets/${encodeURIComponent(id)}/health/vlm`,
        {
          max_samples: opts?.maxSamples ?? 0,
          audit_kind: opts?.auditKind,
          width: opts?.resolution?.[0] ?? 512,
          height: opts?.resolution?.[1] ?? 512,
        },
        { timeout: LONG_REQUEST_TIMEOUT_MS }
      );
      return response.data;
    },

    async patchDataset(id: string, body: Record<string, unknown>): Promise<unknown> {
      const response = await client.patch(`/api/loras/datasets/${encodeURIComponent(id)}`, body);
      return response.data;
    },

    async deleteDataset(id: string): Promise<void> {
      await client.delete(`/api/loras/datasets/${encodeURIComponent(id)}`);
    },

    async uploadImages(datasetId: string, files: File[], defaultPrompt?: string): Promise<unknown> {
      const form = new FormData();
      for (const f of files) form.append('files', f);
      if (defaultPrompt) form.append('default_prompt', defaultPrompt);
      const response = await client.post(
        `/api/loras/datasets/${encodeURIComponent(datasetId)}/images`,
        form,
        {
          headers: { 'Content-Type': 'multipart/form-data' },
          timeout: LONG_REQUEST_TIMEOUT_MS,
        }
      );
      return response.data;
    },

    async setSkippedImages(datasetId: string, files: string[]): Promise<unknown> {
      const response = await client.put(
        `/api/loras/datasets/${encodeURIComponent(datasetId)}/skipped-images`,
        { files }
      );
      return response.data;
    },

    async deleteDatasetImage(datasetId: string, file: string): Promise<unknown> {
      const response = await client.delete(
        `/api/loras/datasets/${encodeURIComponent(datasetId)}/images/${encodeURIComponent(file)}`
      );
      return response.data;
    },

    async importDog6(): Promise<unknown> {
      const response = await client.post('/api/loras/datasets/import-dog6', undefined, {
        timeout: LONG_REQUEST_TIMEOUT_MS,
      });
      return response.data;
    },

    async importAssets(
      datasetId: string,
      assetIds: string[],
      defaultPrompt?: string
    ): Promise<unknown> {
      const response = await client.post(
        `/api/loras/datasets/${encodeURIComponent(datasetId)}/import-assets`,
        { asset_ids: assetIds, default_prompt: defaultPrompt || '' }
      );
      return response.data;
    },

    async listUserAdapters(): Promise<unknown> {
      const response = await client.get('/api/loras/user-adapters');
      return response.data;
    },

    async listDownloadedAdapters(): Promise<unknown> {
      const response = await client.get('/api/loras/downloaded-adapters');
      return response.data;
    },

    async deleteUserAdapter(loraId: string, removeFiles = false): Promise<unknown> {
      const response = await client.delete(
        `/api/loras/user-adapters/${encodeURIComponent(loraId)}`,
        { params: { remove_files: removeFiles } }
      );
      return response.data;
    },

    async registerCheckpoint(
      taskId: string,
      body: { checkpoint: string; name?: string }
    ): Promise<unknown> {
      const response = await client.post(
        `/api/loras/trainings/${encodeURIComponent(taskId)}/register`,
        body
      );
      return response.data;
    },

    datasetImageUrl(datasetId: string, file: string): string {
      return `${API_BASE}/api/loras/datasets/${encodeURIComponent(datasetId)}/file/${encodeURIComponent(file)}`;
    },

    async trainableModels(): Promise<unknown> {
      const response = await client.get('/api/loras/trainable-models');
      return response.data;
    },

    async trainingRequirements(baseModel?: string): Promise<unknown> {
      const response = await client.get('/api/loras/training/requirements', {
        params: baseModel ? { base_model: baseModel } : undefined,
      });
      return response.data;
    },

    async submitTraining(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/loras/trainings', body);
      return response.data;
    },

    async trainingArtifacts(taskId: string): Promise<unknown> {
      const response = await client.get(`/api/loras/trainings/${encodeURIComponent(taskId)}/artifacts`);
      return response.data;
    },

    async trainingQualityVlm(taskId: string): Promise<unknown> {
      const response = await client.post(
        `/api/loras/trainings/${encodeURIComponent(taskId)}/quality/vlm`,
        undefined,
        { timeout: LONG_REQUEST_TIMEOUT_MS }
      );
      return response.data;
    },

    artifactFileUrl(taskId: string, filename: string): string {
      return `${API_BASE}/api/loras/trainings/${encodeURIComponent(taskId)}/artifacts/file/${encodeURIComponent(filename)}`;
    },
  },

  tools: {
    async submitZImageMerge(body: Record<string, unknown>): Promise<unknown> {
      const response = await client.post('/api/tools/z-image/merge', body);
      return response.data;
    },

    async listZImageMergeModels(): Promise<{ models: Array<{ id: string; name: unknown }>; mlx_available: boolean }> {
      const response = await client.get('/api/tools/z-image/merge/models');
      return response.data;
    },

    async listUserMergedZImageModels(): Promise<{
      items: Array<{
        id: string;
        name: string;
        local_path: string;
        template_model?: string;
        created_at?: string;
      }>;
    }> {
      const response = await client.get('/api/tools/z-image/merge/merged');
      return response.data;
    },
  },

  audios: {
    async listGenerations(): Promise<unknown> {
      const response = await client.get('/api/audios/generations');
      return response.data;
    },

    async createGeneration(body: Record<string, unknown> = {}): Promise<unknown> {
      const response = await client.post('/api/audios/generations', body);
      return response.data;
    },

    async createEdit(body: Record<string, unknown> = {}): Promise<unknown> {
      const response = await client.post('/api/audios/edits', body);
      return response.data;
    },

    async createLm(body: Record<string, unknown> = {}): Promise<unknown> {
      const response = await client.post('/api/audios/lm', body);
      return response.data;
    },
  },
};

export default api;