//! danmo-audio-generate — 音乐/歌曲生成 CLI（对应 POST /api/audios/generations）。
//!
//! 用法:
//!   danmo-audio-generate --model ace-step-1.5 --prompt "epic orchestral" \
//!       --duration 30 --output out.wav
//!   danmo-audio-generate --model ace-step-1.5 --prompt "lofi" \
//!       --lyrics-file song.lrc --vocal-language zh --output song.wav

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
    if let Some(path) = args.get("lyrics-file") {
        let lyrics = std::fs::read_to_string(path)
            .map_err(|error| format!("lyrics file {path}: {error}"))?;
        request.insert("lyrics".into(), json!(lyrics));
    } else {
        danmo_cli::apply_text(&mut request, &args, "lyrics")?;
    }
    request.entry("lyrics").or_insert_with(|| json!(""));
    if args.has("instrumental") {
        request.insert("instrumental".into(), json!(true));
    }
    danmo_cli::apply_options(
        &mut request,
        &args,
        &[
            "title",
            "n",
            "duration",
            "seed",
            "steps",
            "guidance",
            "vocal-type",
            "vocal-language",
            "bpm",
            "keyscale",
            "timesignature",
            "audio-format",
            "denoise",
            "lm-expansion",
            "dcw-enabled",
            "dcw-mode",
            "dcw-wavelet",
            "dcw-scaler",
            "dcw-high-scaler",
        ],
    )?;
    let loras = danmo_cli::collect_loras(&host, &args)?;
    if !loras.is_empty() {
        request.insert("adapters".into(), json!(loras));
    }
    danmo_cli::run_task_with_options(
        &host,
        "audio.generation",
        &model,
        json!(request),
        danmo_cli::RunOptions::from_args(&args),
    )
}

const USAGE: &str = "danmo-audio-generate (--model ID[:version] --prompt TEXT | --request-json JSON | --request-file PATH) --output FILE
  [--lyrics TEXT | --lyrics-file PATH] [--instrumental] [--n N]
  [--duration SEC] [--seed N] [--steps N] [--guidance F]
  [--vocal-type TEXT] [--vocal-language LANG] [--bpm N]
  [--keyscale TEXT] [--timesignature TEXT] [--audio-format wav|mp3|flac]
  [--denoise ID] [--lm-expansion auto|format|off] [--lora ID|PATH[:WEIGHT]]...
  [--request-json JSON | --request-file PATH|-] [--dry-run] [--json]
  [--workspace DIR] [--registry FILE]
  Request JSON matches POST /api/audios/generations; explicit flags override it.";
