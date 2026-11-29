//! danmo-generate — 文生图 CLI（对应 POST /api/images/generations）。
//!
//! 用法:
//!   danmo-generate --model z-image-turbo --prompt "a mountain" --output out.png
//!   danmo-generate --model flux2-klein-4b --prompt "a cat" --steps 4 --seed 1 --output cat.png
//!   danmo-generate --model z-image-turbo --prompt "..." \
//!       --lora user-lora-abc:0.9 --controlnet z-image-turbo-fun-controlnet-union \
//!       --control-image ref.png --controlnet-strength 0.8 --output out.png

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
    if args.has("no-pe") {
        request.insert("use_pe".into(), json!(false));
    }
    danmo_cli::apply_options(
        &mut request,
        &args,
        &[
            "title",
            "size",
            "n",
            "steps",
            "guidance",
            "seed",
            "scheduler",
            "scheduler-shift",
            "use-empirical-mu",
        ],
    )?;
    danmo_cli::apply_image_layout_options(&mut request, &args)?;
    let loras = danmo_cli::collect_loras(&host, &args)?;
    if !loras.is_empty() {
        request.insert("adapters".into(), json!(loras));
    }
    if let Some(controlnet) = args.get("controlnet") {
        let image = args.require("control-image")?;
        let weight = args.f32("controlnet-strength")?.unwrap_or(0.8);
        request.insert(
            "structural_guide".into(),
            json!({
                "asset_id": image,
                "model_id": controlnet,
                "weight": weight,
            }),
        );
    }
    danmo_cli::run_task_with_options(
        &host,
        "image.generation",
        &model,
        json!(request),
        danmo_cli::RunOptions::from_args(&args),
    )
}

const USAGE: &str = "danmo-generate (--model ID[:version] --prompt TEXT | --request-json JSON | --request-file PATH) --output FILE
  [--negative-prompt TEXT] [--title TEXT] [--size WxH] [--n N]
  [--steps N] [--guidance F] [--seed N] [--scheduler ID] [--scheduler-shift F]
  [--use-empirical-mu BOOL] [--no-pe]
  [--boxes JSON|@PATH] [--prompt-mode upsample|caption] [--no-pup]
  [--lora ID|PATH[:WEIGHT]]... (weight 0..2, default 1.0)
  [--controlnet MODEL --control-image PATH [--controlnet-strength F]]
  [--request-json JSON | --request-file PATH|-] [--dry-run] [--json]
  [--workspace DIR] [--registry FILE]
  Request JSON matches POST /api/images/generations; explicit flags override it.";
