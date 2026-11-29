//! danmo-edit — 图像编辑 CLI（对应 POST /api/images/edits）。
//!
//! 用法:
//!   danmo-edit --model flux2-klein-4b --operation rewrite --source-image in.png \
//!       --prompt "make the apple green" --source-fidelity 0.35 --output out.png
//!   danmo-edit --model z-image-turbo --operation rewrite --source-image in.png \
//!       --prompt "..." --lora user-lora-abc:0.9 --output out.png

use serde_json::json;

fn main() {
    danmo_cli::finish(run());
}

fn run() -> Result<(), String> {
    let args = danmo_cli::Args::parse_env()?;
    if args.has("help") {
        println!("{}", USAGE);
        return Ok(());
    }
    let host = danmo_cli::Host::new(&args)?;
    let mut request = danmo_cli::request_body(&args)?;
    let model = danmo_cli::request_model(&mut request, &args)?;
    danmo_cli::apply_text(&mut request, &args, "operation")?;
    danmo_cli::require_text(&request, "operation")?;
    if let Some(source) = args.get("source-image") {
        request.insert("source_asset_id".into(), json!(source));
    }
    danmo_cli::require_text_flag(&request, "source_asset_id", "source-image")?;
    danmo_cli::apply_text(&mut request, &args, "prompt")?;
    danmo_cli::require_text(&request, "prompt")?;
    danmo_cli::apply_text(&mut request, &args, "negative-prompt")?;
    request
        .entry("negative_prompt")
        .or_insert_with(|| json!(""));
    if let Some(mask) = args.get("mask-image") {
        request.insert("mask_asset_id".into(), json!(mask));
    }
    let references: Vec<&str> = args.all("reference-image");
    if !references.is_empty() {
        request.insert("reference_asset_ids".into(), json!(references));
    }
    danmo_cli::apply_options(
        &mut request,
        &args,
        &[
            "title",
            "source-fidelity",
            "size",
            "n",
            "steps",
            "guidance",
            "seed",
            "scheduler",
        ],
    )?;
    if let Some(metadata) = args.get("metadata") {
        let metadata: serde_json::Value =
            serde_json::from_str(metadata).map_err(|error| format!("--metadata: {error}"))?;
        if !metadata.is_object() {
            return Err("--metadata must be a JSON object".into());
        }
        request.insert("metadata".into(), metadata);
    }
    danmo_cli::apply_image_layout_options(&mut request, &args)?;
    let loras = danmo_cli::collect_loras(&host, &args)?;
    if !loras.is_empty() {
        request.insert("adapters".into(), json!(loras));
    }
    danmo_cli::run_task_with_options(
        &host,
        "image.edit",
        &model,
        json!(request),
        danmo_cli::RunOptions::from_args(&args),
    )
}

const USAGE: &str =
    "danmo-edit (--model ID[:version] --operation OP --source-image PATH --prompt TEXT | --request-json JSON | --request-file PATH) --output FILE
  OP: rewrite | retouch | extend (family-dependent)
  [--mask-image PATH] [--reference-image PATH]... [--source-fidelity F]
  [--title TEXT] [--size WxH] [--n N] [--steps N] [--guidance F] [--seed N] [--scheduler ID]
  [--metadata JSON] [--boxes JSON|@PATH] [--prompt-mode upsample|caption] [--no-pup]
  [--lora ID|PATH[:WEIGHT]]...
  [--request-json JSON | --request-file PATH|-] [--dry-run] [--json]
  [--workspace DIR] [--registry FILE]
  Request JSON matches POST /api/images/edits; explicit flags override it.
  --metadata keys already set are kept; the model card fills the rest.";
