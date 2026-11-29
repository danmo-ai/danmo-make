//! danmo-audio-edit — 音频编辑 CLI（对应 POST /api/audios/edits：cover / repaint / lego / …）。
//!
//! 用法:
//!   danmo-audio-edit --model ace-step-1.5 --task cover --source-audio song.wav \
//!       --prompt "lofi cover" --lyrics-file cover.lrc --output cover.wav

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
    danmo_cli::apply_text(&mut request, &args, "task")?;
    if !request.contains_key("task")
        && request.get("operation").and_then(serde_json::Value::as_str) == Some("cover")
    {
        request.insert("task".into(), json!("cover"));
    }
    request
        .entry("task")
        .or_insert_with(|| json!("cover-nofsq"));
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
    danmo_cli::apply_text(&mut request, &args, "source-audio")?;
    if request
        .get("source_audio")
        .and_then(serde_json::Value::as_str)
        .is_none()
        && request
            .get("source_asset_id")
            .and_then(serde_json::Value::as_str)
            .is_none()
    {
        return Err(
            "source_audio is required; pass --source-audio or request JSON \"source_audio\"".into(),
        );
    }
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
            "source-fidelity",
            "audio-cover-strength",
            "cover-noise-strength",
            "region-start-sec",
            "region-end-sec",
            "repaint-injection-ratio",
            "repaint-crossfade-frames",
            "timbre-from-source",
            "track",
            "audio-format",
            "denoise",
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
        "audio.edit",
        &model,
        json!(request),
        danmo_cli::RunOptions::from_args(&args),
    )
}

const USAGE: &str =
    "danmo-audio-edit (--model ID[:version] --source-audio PATH --prompt TEXT | --request-json JSON | --request-file PATH) --output FILE
  [--task cover|cover-nofsq|repaint|lego|extract|complete]
  [--lyrics TEXT | --lyrics-file PATH] [--instrumental] [--n N]
  [--duration SEC] [--seed N] [--steps N] [--guidance F] [--source-fidelity F]
  [--region-start-sec SEC] [--region-end-sec SEC] [--track TEXT]
  [--audio-cover-strength F] [--cover-noise-strength F]
  [--repaint-injection-ratio F] [--repaint-crossfade-frames N]
  [--timbre-from-source BOOL] [--vocal-language LANG] [--bpm N]
  [--audio-format wav|mp3|flac] [--lora ID|PATH[:WEIGHT]]...
  [--request-json JSON | --request-file PATH|-] [--dry-run] [--json]
  [--workspace DIR] [--registry FILE]
  Request JSON matches POST /api/audios/edits; explicit flags override it.";
