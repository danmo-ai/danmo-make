//! danmo-video-edit — 视频编辑 / i2v animate CLI（对应 POST /api/videos/edits）。
//!
//! 用法:
//!   danmo-video-edit --model ltx-2.5-distilled:mlx-q4 --source-image first.png \
//!       --prompt "the cube rotates" --num-frames 25 --output out.mp4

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
    danmo_cli::apply_options(
        &mut request,
        &args,
        &[
            "size",
            "steps",
            "guidance",
            "shift",
            "seed",
            "num-frames",
            "fps",
        ],
    )?;
    danmo_cli::run_task_with_options(
        &host,
        "video.edit",
        &model,
        json!(request),
        danmo_cli::RunOptions::from_args(&args),
    )
}

const USAGE: &str =
    "danmo-video-edit (--model ID[:version] --source-image PATH --prompt TEXT | --request-json JSON | --request-file PATH) --output FILE
  [--negative-prompt TEXT] [--size WxH] [--steps N] [--guidance F] [--shift F]
  [--seed N] [--num-frames N] [--fps N]
  [--request-json JSON | --request-file PATH|-] [--dry-run] [--json]
  [--workspace DIR] [--registry FILE]
  Request JSON matches POST /api/videos/edits; explicit flags override it.";
