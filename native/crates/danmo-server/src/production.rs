use crate::app::{
    prepare_accept, prepare_image_request, prepare_image_upscale_request, AppState, PreparedTask,
};
use crate::product::{asset_json, fail, resolve_asset_fs_path, task_json, ApiError};
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use danmo_contracts::TaskKind;
use danmo_store::{
    GenerationBatchRow, NewGenerationBatch, NewGenerationBatchTask, ProductionTaskSpec, TaskRow,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{Cursor, Write};
use std::path::Path as FsPath;
use uuid::Uuid;
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

const MAX_BATCH_OUTPUTS: usize = 100;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/api/images/batches", get(list_batches).post(create_batch))
        .route("/api/images/batches/:id", get(get_batch))
        .route("/api/images/batches/:id/cancel", post(cancel_batch))
        .route("/api/images/batches/:id/retry", post(retry_batch))
        .route(
            "/api/settings/generation-recipes",
            get(get_recipes).post(save_recipe),
        )
        .route(
            "/api/settings/generation-recipes/:name",
            axum::routing::delete(delete_recipe),
        )
        .route("/api/assets/export", post(export_assets))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ImageBatchRequest {
    #[serde(default)]
    title: String,
    operation: String,
    #[serde(default)]
    base_request: Value,
    #[serde(default)]
    prompts: Vec<String>,
    #[serde(default)]
    source_asset_ids: Vec<String>,
    #[serde(default)]
    seed_policy: String,
    seed: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct ListBatchesQuery {
    limit: Option<i64>,
    offset: Option<i64>,
}

async fn create_batch(
    State(state): State<AppState>,
    Json(body): Json<ImageBatchRequest>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let seed_policy = if body.seed_policy.trim().is_empty() {
        "increment"
    } else {
        body.seed_policy.as_str()
    };
    if !matches!(seed_policy, "increment" | "fixed" | "random") {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "seed_policy must be increment, fixed, or random",
        ));
    }
    let (prepared, title) = match body.operation.as_str() {
        "create" => (
            prepare_create_tasks(&state, &body, seed_policy)?,
            batch_title(&body, "Image batch"),
        ),
        "upscale" => (
            prepare_upscale_tasks(&state, &body)?,
            batch_title(&body, "Upscale batch"),
        ),
        _ => {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                "operation must be create or upscale",
            ))
        }
    };
    let batch = NewGenerationBatch {
        id: Uuid::new_v4().to_string(),
        title,
        operation: body.operation.clone(),
        plan_json: serde_json::to_string(&body)
            .map_err(|err| fail(StatusCode::BAD_REQUEST, err.to_string()))?,
        seed_policy: seed_policy.into(),
        retry_of: None,
    };
    let detail = commit_batch(&state, batch, prepared)?;
    Ok((StatusCode::ACCEPTED, Json(detail)))
}

fn batch_title(body: &ImageBatchRequest, fallback: &str) -> String {
    let title = body.title.trim();
    if title.is_empty() {
        fallback.into()
    } else {
        title.chars().take(160).collect()
    }
}

fn prepare_create_tasks(
    state: &AppState,
    body: &ImageBatchRequest,
    seed_policy: &str,
) -> Result<Vec<PreparedTask>, ApiError> {
    let prompts: Vec<String> = body
        .prompts
        .iter()
        .map(|prompt| prompt.trim().to_string())
        .filter(|prompt| !prompt.is_empty())
        .collect();
    if prompts.is_empty() {
        return Err(fail(StatusCode::BAD_REQUEST, "prompts are required"));
    }
    let base = body
        .base_request
        .as_object()
        .ok_or_else(|| fail(StatusCode::BAD_REQUEST, "base_request must be an object"))?;
    let n = base.get("n").and_then(Value::as_u64).unwrap_or(1);
    if n == 0 {
        return Err(fail(StatusCode::BAD_REQUEST, "n must be at least 1"));
    }
    let total = (n as usize)
        .checked_mul(prompts.len())
        .ok_or_else(|| fail(StatusCode::BAD_REQUEST, "batch output count overflow"))?;
    if total > MAX_BATCH_OUTPUTS {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            format!("a batch cannot exceed {MAX_BATCH_OUTPUTS} outputs"),
        ));
    }
    let base_seed = body
        .seed
        .or_else(|| base.get("seed").and_then(Value::as_i64))
        .unwrap_or_else(random_seed);
    let mut random_seeds = HashSet::new();
    let mut prepared = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.iter().enumerate() {
        let seed = match seed_policy {
            "fixed" => base_seed,
            "increment" => base_seed
                .checked_add(index as i64)
                .ok_or_else(|| fail(StatusCode::BAD_REQUEST, "seed increment overflow"))?,
            "random" => loop {
                let candidate = random_seed();
                if random_seeds.insert(candidate) {
                    break candidate;
                }
            },
            _ => unreachable!(),
        };
        let mut request_body = body.base_request.clone();
        request_body["prompt"] = json!(prompt);
        request_body["seed"] = json!(seed);
        request_body["n"] = json!(n);
        let request = prepare_image_request(state, request_body)?;
        prepared.push(
            prepare_accept(
                state,
                TaskKind::ImageGeneration,
                &request.model,
                &request,
                &request.priority,
            )
            .map_err(|(status, detail)| fail(status, detail))?,
        );
    }
    Ok(prepared)
}

fn prepare_upscale_tasks(
    state: &AppState,
    body: &ImageBatchRequest,
) -> Result<Vec<PreparedTask>, ApiError> {
    if body.source_asset_ids.is_empty() {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "source_asset_ids are required for an upscale batch",
        ));
    }
    if body.source_asset_ids.len() > MAX_BATCH_OUTPUTS {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            format!("a batch cannot exceed {MAX_BATCH_OUTPUTS} outputs"),
        ));
    }
    let mut seen = HashSet::new();
    let mut prepared = Vec::with_capacity(body.source_asset_ids.len());
    for asset_id in &body.source_asset_ids {
        if asset_id.trim().is_empty() || !seen.insert(asset_id) {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                "source_asset_ids must be non-empty and unique",
            ));
        }
        let asset = state
            .scheduler
            .get_asset(asset_id)
            .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
            .ok_or_else(|| {
                fail(
                    StatusCode::NOT_FOUND,
                    format!("asset not found: {asset_id}"),
                )
            })?;
        if asset.kind != "image" {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("asset is not an image: {asset_id}"),
            ));
        }
        let mut request_body = body.base_request.clone();
        request_body["source_asset_id"] = json!(asset_id);
        request_body["n"] = json!(1);
        let request = prepare_image_upscale_request(state, request_body)?;
        prepared.push(
            prepare_accept(
                state,
                TaskKind::ImageUpscale,
                &request.model,
                &request,
                &request.priority,
            )
            .map_err(|(status, detail)| fail(status, detail))?,
        );
    }
    Ok(prepared)
}

fn commit_batch(
    state: &AppState,
    batch: NewGenerationBatch,
    prepared: Vec<PreparedTask>,
) -> Result<Value, ApiError> {
    let tasks: Vec<NewGenerationBatchTask> = prepared
        .into_iter()
        .enumerate()
        .map(|(index, task)| NewGenerationBatchTask {
            batch_index: index as i64,
            task: ProductionTaskSpec {
                id: task.id,
                kind: task.kind.as_str().into(),
                model_id: task.model_id,
                params: task.params,
                priority: task.priority,
            },
        })
        .collect();
    state
        .scheduler
        .submit_generation_batch(&batch, &tasks)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let row = state
        .scheduler
        .generation_batch(&batch.id)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
        .ok_or_else(|| {
            fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                "submitted batch is missing",
            )
        })?;
    batch_json(state, &row, true)
}

async fn list_batches(
    State(state): State<AppState>,
    Query(query): Query<ListBatchesQuery>,
) -> Result<Json<Value>, ApiError> {
    let rows = state
        .scheduler
        .list_generation_batches(
            query.limit.unwrap_or(100).clamp(1, 500),
            query.offset.unwrap_or(0).max(0),
        )
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let mut items = Vec::with_capacity(rows.len());
    for row in &rows {
        items.push(batch_json(&state, row, false)?);
    }
    Ok(Json(json!({ "items": items })))
}

async fn get_batch(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let row = load_batch(&state, &id)?;
    Ok(Json(batch_json(&state, &row, true)?))
}

async fn cancel_batch(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let row = load_batch(&state, &id)?;
    let tasks = state
        .scheduler
        .batch_tasks(&id)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let mut cancelled = Vec::new();
    for task in tasks
        .iter()
        .filter(|task| matches!(task.status.as_str(), "queued" | "running"))
    {
        match state
            .scheduler
            .cancel(&task.id)
            .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
        {
            "ok" => cancelled.push(task.id.clone()),
            "not_cancellable" => {}
            _ => {
                return Err(fail(
                    StatusCode::CONFLICT,
                    format!("cannot cancel task {}", task.id),
                ))
            }
        }
    }
    Ok(Json(
        json!({ "ok": true, "cancelled": cancelled, "batch": batch_json(&state, &row, true)? }),
    ))
}

async fn retry_batch(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let original = load_batch(&state, &id)?;
    let tasks = state
        .scheduler
        .batch_tasks(&id)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let retryable: Vec<&TaskRow> = tasks
        .iter()
        .filter(|task| matches!(task.status.as_str(), "failed" | "cancelled"))
        .collect();
    if retryable.is_empty() {
        return Err(fail(
            StatusCode::CONFLICT,
            "batch has no failed or cancelled tasks",
        ));
    }
    let mut prepared = Vec::with_capacity(retryable.len());
    for task in retryable {
        let params: Value = serde_json::from_str(&task.params)
            .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
        let request_body = params.get("request").cloned().unwrap_or_else(|| json!({}));
        match task.kind.as_str() {
            "image.generation" => {
                let request = prepare_image_request(&state, request_body)?;
                prepared.push(
                    prepare_accept(
                        &state,
                        TaskKind::ImageGeneration,
                        &request.model,
                        &request,
                        &request.priority,
                    )
                    .map_err(|(status, detail)| fail(status, detail))?,
                );
            }
            "image.upscale" => {
                let request = prepare_image_upscale_request(&state, request_body)?;
                prepared.push(
                    prepare_accept(
                        &state,
                        TaskKind::ImageUpscale,
                        &request.model,
                        &request,
                        &request.priority,
                    )
                    .map_err(|(status, detail)| fail(status, detail))?,
                );
            }
            _ => return Err(fail(StatusCode::BAD_REQUEST, "unsupported batch task kind")),
        }
    }
    let batch = NewGenerationBatch {
        id: Uuid::new_v4().to_string(),
        title: format!("{} · retry", original.title)
            .chars()
            .take(160)
            .collect(),
        operation: original.operation.clone(),
        plan_json: original.plan_json.clone(),
        seed_policy: original.seed_policy.clone(),
        retry_of: Some(original.id.clone()),
    };
    let detail = commit_batch(&state, batch, prepared)?;
    Ok((StatusCode::ACCEPTED, Json(detail)))
}

fn load_batch(state: &AppState, id: &str) -> Result<GenerationBatchRow, ApiError> {
    state
        .scheduler
        .generation_batch(id)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "generation batch not found"))
}

fn batch_json(state: &AppState, row: &GenerationBatchRow, detail: bool) -> Result<Value, ApiError> {
    let tasks = state
        .scheduler
        .batch_tasks(&row.id)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let count = |status: &str| tasks.iter().filter(|task| task.status == status).count();
    let queued = count("queued");
    let running = count("running");
    let completed = count("completed");
    let failed = count("failed");
    let cancelled = count("cancelled");
    let status = if running > 0 {
        "running"
    } else if queued > 0 {
        "queued"
    } else if !tasks.is_empty() && completed == tasks.len() {
        "completed"
    } else if !tasks.is_empty() && cancelled == tasks.len() {
        "cancelled"
    } else if failed > 0 {
        "failed"
    } else {
        "partial"
    };
    let progress = if tasks.is_empty() {
        0.0
    } else {
        tasks.iter().map(|task| task.progress).sum::<f64>() / tasks.len() as f64
    };
    let total_outputs: usize = tasks
        .iter()
        .map(|task| {
            if task.kind == "image.generation" {
                serde_json::from_str::<Value>(&task.params)
                    .ok()
                    .and_then(|params| params.pointer("/request/n").and_then(Value::as_u64))
                    .unwrap_or(1) as usize
            } else {
                1
            }
        })
        .sum();
    let models: Vec<String> = tasks
        .iter()
        .map(|task| task.model_id.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let plan: Value = serde_json::from_str(&row.plan_json).unwrap_or_else(|_| json!({}));
    let mut value = json!({
        "id": row.id,
        "title": row.title,
        "operation": row.operation,
        "status": status,
        "progress": progress,
        "seed_policy": row.seed_policy,
        "retry_of": row.retry_of,
        "created_at": row.created_at,
        "task_count": tasks.len(),
        "total_outputs": total_outputs,
        "models": models,
        "counts": {
            "queued": queued,
            "running": running,
            "completed": completed,
            "failed": failed,
            "cancelled": cancelled,
        },
        "can_cancel": queued + running > 0,
        "can_retry": failed + cancelled > 0,
        "plan": plan,
    });
    if detail {
        let mut task_values = Vec::with_capacity(tasks.len());
        let mut assets = Vec::new();
        for task in &tasks {
            task_values.push(task_json(task, None));
            for asset_id in asset_ids_for_task(task)? {
                if let Some(asset) = state
                    .scheduler
                    .get_asset(&asset_id)
                    .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
                {
                    assets.push(asset_json(&asset));
                }
            }
        }
        value["tasks"] = json!(task_values);
        value["assets"] = json!(assets);
        value["asset_count"] = json!(assets.len());
    }
    Ok(value)
}

fn asset_ids_for_task(task: &TaskRow) -> Result<Vec<String>, ApiError> {
    let Some(result) = task.result.as_deref() else {
        return Ok(Vec::new());
    };
    let value: Value = serde_json::from_str(result)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let mut ids: Vec<String> = value
        .get("asset_ids")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    if ids.is_empty() {
        if let Some(primary) = value.get("primary_asset_id").and_then(Value::as_str) {
            ids.push(primary.into());
        }
    }
    Ok(ids)
}

fn random_seed() -> i64 {
    (Uuid::new_v4().as_u128() % 2_147_483_647) as i64
}

#[derive(Debug, Deserialize)]
struct RecipeBody {
    name: String,
    recipe: Value,
}

async fn get_recipes(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    Ok(Json(read_recipes(&state)?))
}

async fn save_recipe(
    State(state): State<AppState>,
    Json(body): Json<RecipeBody>,
) -> Result<Json<Value>, ApiError> {
    let name = body.name.trim();
    if name.is_empty() {
        return Err(fail(StatusCode::BAD_REQUEST, "name is required"));
    }
    validate_recipe(&body.recipe)?;
    let mut recipes = read_recipes(&state)?;
    recipes[name] = body.recipe;
    write_recipes(&state, &recipes)?;
    Ok(Json(recipes))
}

async fn delete_recipe(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let mut recipes = read_recipes(&state)?;
    if let Some(object) = recipes.as_object_mut() {
        object.remove(&name);
    }
    write_recipes(&state, &recipes)?;
    Ok(Json(json!({ "ok": true })))
}

fn recipes_path(state: &AppState) -> std::path::PathBuf {
    state
        .workspace
        .join("config")
        .join("generation_recipes.json")
}

fn read_recipes(state: &AppState) -> Result<Value, ApiError> {
    let path = recipes_path(state);
    if !path.exists() {
        return Ok(json!({}));
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let value: Value = serde_json::from_str(&text).map_err(|err| {
        fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("invalid generation recipes: {err}"),
        )
    })?;
    if !value.is_object() {
        return Err(fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation recipes must be an object",
        ));
    }
    Ok(value)
}

fn validate_recipe(recipe: &Value) -> Result<(), ApiError> {
    let object = recipe
        .as_object()
        .ok_or_else(|| fail(StatusCode::BAD_REQUEST, "recipe must be an object"))?;
    if object.get("schema_version").and_then(Value::as_u64) != Some(1) {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "recipe schema_version must be 1",
        ));
    }
    if object.get("media").and_then(Value::as_str) != Some("image") {
        return Err(fail(StatusCode::BAD_REQUEST, "recipe media must be image"));
    }
    if !matches!(
        object.get("action").and_then(Value::as_str),
        Some("create" | "upscale")
    ) {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "recipe action must be create or upscale",
        ));
    }
    if object
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .is_empty()
    {
        return Err(fail(StatusCode::BAD_REQUEST, "recipe model is required"));
    }
    if !object.get("params").is_some_and(Value::is_object) {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "recipe params must be an object",
        ));
    }
    Ok(())
}

fn write_recipes(state: &AppState, recipes: &Value) -> Result<(), ApiError> {
    let path = recipes_path(state);
    let parent = path
        .parent()
        .ok_or_else(|| fail(StatusCode::INTERNAL_SERVER_ERROR, "invalid recipe path"))?;
    std::fs::create_dir_all(parent)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let temp = path.with_extension(format!("json.{}.tmp", Uuid::new_v4()));
    let bytes = serde_json::to_vec_pretty(recipes)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    std::fs::write(&temp, bytes)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    std::fs::rename(&temp, &path)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    Ok(())
}

#[derive(Debug, Deserialize)]
struct ExportAssetsBody {
    #[serde(default)]
    asset_ids: Vec<String>,
    batch_id: Option<String>,
}

async fn export_assets(
    State(state): State<AppState>,
    Json(body): Json<ExportAssetsBody>,
) -> Result<Response, ApiError> {
    if body.asset_ids.is_empty() == body.batch_id.as_deref().unwrap_or("").is_empty() {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "provide asset_ids or batch_id",
        ));
    }
    tokio::task::spawn_blocking(move || build_export(&state, &body))
        .await
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
}

fn build_export(state: &AppState, body: &ExportAssetsBody) -> Result<Response, ApiError> {
    let assets = if let Some(batch_id) = body.batch_id.as_deref() {
        let batch = load_batch(state, batch_id)?;
        let tasks = state
            .scheduler
            .batch_tasks(batch_id)
            .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
        let mut ids = Vec::new();
        for task in tasks.iter().filter(|task| task.status == "completed") {
            ids.extend(asset_ids_for_task(task)?);
        }
        if ids.is_empty() {
            return Err(fail(StatusCode::CONFLICT, "batch has no completed assets"));
        }
        (batch.title, ids)
    } else {
        if body.asset_ids.len() > MAX_BATCH_OUTPUTS {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("cannot export more than {MAX_BATCH_OUTPUTS} assets"),
            ));
        }
        ("Image selection".into(), body.asset_ids.clone())
    };
    let (title, ids) = assets;
    let mut seen = HashSet::new();
    let mut entries = Vec::with_capacity(ids.len());
    let mut manifest_assets = Vec::with_capacity(ids.len());
    for id in ids {
        if !seen.insert(id.clone()) {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("duplicate asset id: {id}"),
            ));
        }
        let asset = state
            .scheduler
            .get_asset(&id)
            .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
            .ok_or_else(|| fail(StatusCode::NOT_FOUND, format!("asset not found: {id}")))?;
        let path = resolve_asset_fs_path(&state.outputs, &state.workspace, &asset.file_path);
        let bytes = std::fs::read(&path).map_err(|err| {
            fail(
                StatusCode::NOT_FOUND,
                format!("asset file is missing: {}: {err}", path.display()),
            )
        })?;
        let task = match asset.source_task_id.as_deref() {
            Some(task_id) => state
                .scheduler
                .get(task_id)
                .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?,
            None => None,
        };
        let original = FsPath::new(&asset.file_path)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("asset.bin");
        let filename = format!(
            "{:03}-{}-{}",
            entries.len() + 1,
            asset.id,
            safe_export_name(original)
        );
        manifest_assets.push(json!({
            "asset": asset_json(&asset),
            "task": task.as_ref().map(|row| task_json(row, None)),
            "export_filename": filename,
        }));
        entries.push((filename, bytes));
    }
    let manifest = json!({
        "schema_version": 1,
        "title": title,
        "batch_id": body.batch_id,
        "assets": manifest_assets,
    });
    let bytes = write_export_zip(entries, &manifest)?;
    let download_name = format!(
        "danmo-image-export-{}.zip",
        Uuid::new_v4()
            .simple()
            .to_string()
            .chars()
            .take(8)
            .collect::<String>()
    );
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/zip")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{download_name}\""),
        )
        .body(axum::body::Body::from(bytes))
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))
}

fn write_export_zip(
    entries: Vec<(String, Vec<u8>)>,
    manifest: &Value,
) -> Result<Vec<u8>, ApiError> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    for (filename, bytes) in entries {
        writer
            .start_file(filename, SimpleFileOptions::default())
            .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
        writer
            .write_all(&bytes)
            .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    }
    writer
        .start_file("manifest.json", SimpleFileOptions::default())
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    let manifest_bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    writer
        .write_all(&manifest_bytes)
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;
    Ok(writer
        .finish()
        .map_err(|err| fail(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?
        .into_inner())
}

fn safe_export_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.trim().chars() {
        if ch.is_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('_');
        } else {
            out.push('_');
        }
        if out.chars().count() >= 96 {
            break;
        }
    }
    let trimmed = out.trim_matches('.');
    if trimmed.is_empty() {
        "asset".into()
    } else {
        trimmed.into()
    }
}

#[cfg(test)]
mod tests {
    use super::{safe_export_name, write_export_zip};
    use serde_json::{json, Value};
    use std::io::{Cursor, Read};

    #[test]
    fn export_names_remove_path_and_control_characters() {
        assert_eq!(safe_export_name("  product shot.png "), "product_shot.png");
        assert_eq!(safe_export_name("../../secret\n.png"), "_.._secret_.png");
        assert_eq!(safe_export_name("..."), "asset");
    }

    #[test]
    fn zip_contains_original_bytes_and_complete_manifest() {
        let manifest = json!({
            "schema_version": 1,
            "assets": [{"export_filename": "001-ast_1-image.png", "task": {"params": {"request": {"seed": 42}}}}],
        });
        let bytes = write_export_zip(
            vec![("001-ast_1-image.png".into(), vec![1, 3, 3, 7])],
            &manifest,
        )
        .unwrap_or_else(|error| panic!("zip failed: {}", error.detail));
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
        assert_eq!(archive.len(), 2);
        let mut image = Vec::new();
        archive
            .by_name("001-ast_1-image.png")
            .unwrap()
            .read_to_end(&mut image)
            .unwrap();
        assert_eq!(image, [1, 3, 3, 7]);
        let mut manifest_text = String::new();
        archive
            .by_name("manifest.json")
            .unwrap()
            .read_to_string(&mut manifest_text)
            .unwrap();
        let restored: Value = serde_json::from_str(&manifest_text).unwrap();
        assert_eq!(restored, manifest);
    }
}
