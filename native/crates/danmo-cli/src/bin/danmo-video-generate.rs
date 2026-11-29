//! danmo-video-generate — 文生视频 CLI（对应 POST /api/videos/generations）。
//!
//! 用法:
//!   danmo-video-generate --model ltx-2.5-distilled:mlx-q4 \
//!       --prompt "a red cube rotates on a desk" --num-frames 25 --fps 24 --output out.mp4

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
    let loras = danmo_cli::collect_loras(&host, &args)?;
    if !loras.is_empty() {
        request.insert("adapters".into(), json!(loras));
    }
    danmo_cli::run_task_with_options(
        &host,
        "video.generation",
        &model,
        json!(request),
        danmo_cli::RunOptions::from_args(&args),
    )
}

const USAGE: &str = "danmo-video-generate (--model ID[:version] --prompt TEXT | --request-json JSON | --request-file PATH) --output FILE
  [--negative-prompt TEXT] [--size WxH] [--steps N] [--guidance F] [--shift F]
  [--seed N] [--num-frames N] [--fps N] [--lora ID|PATH[:WEIGHT]]...
  [--request-json JSON | --request-file PATH|-] [--dry-run] [--json]
  [--workspace DIR] [--registry FILE]
  Request JSON matches POST /api/videos/generations, including media_references;
  explicit flags override it.";
