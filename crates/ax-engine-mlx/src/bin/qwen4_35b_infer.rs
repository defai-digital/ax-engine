//! Bounded local Qwen4-35B inference with an externally encoded request.
use ax_engine_mlx::qwen4_moe::{Qwen4MoeRequest, Qwen4MoeSession};
use std::{io::Read, path::Path, process::ExitCode};

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if matches!(args.as_slice(), [flag] if flag == "--version") {
        println!("AX Engine v{} (qwen4_35b_infer)", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if let [mode, root] = args.as_slice()
        && (mode == "--check-pack" || mode == "--check-vision-pack")
    {
        Qwen4MoeSession::check_pack(Path::new(root), mode == "--check-vision-pack")?;
        println!("Pack metadata validated.");
        return Ok(());
    }
    let (root, draft) = match args.as_slice() {
        [root] => (root, None),
        [root, flag, draft] if flag == "--dflash2" => (root, Some(draft)),
        _ => {
            return Err(
                "usage: qwen4_35b_infer MODEL_DIR [--dflash2 DRAFT_DIR] < request.json".into(),
            );
        }
    };
    if root == "--help" {
        println!(
            "Usage: qwen4_35b_infer MODEL_DIR [--dflash2 DRAFT_DIR] < request.json\n       qwen4_35b_infer --check-pack|--check-vision-pack MODEL_DIR\nReads token_ids, max_new_tokens and optional media.images. The explicit experimental DFlash2 route accepts text only. Prints generated token IDs."
        );
        return Ok(());
    }
    let mut input = Vec::new();
    const LIMIT: u64 = 40 * 1024 * 1024;
    std::io::stdin()
        .lock()
        .take(LIMIT + 1)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    if input.len() as u64 > LIMIT {
        return Err("request exceeds 40 MiB".into());
    }
    let request: Qwen4MoeRequest = serde_json::from_slice(&input).map_err(|e| e.to_string())?;
    request.validate()?;
    let mut session = match draft {
        Some(_) if !request.media.is_empty() => {
            return Err("Qwen4 DFlash2 requires a text-only request".into());
        }
        Some(dir) => Qwen4MoeSession::open_with_dflash2(Path::new(root), Path::new(dir))?,
        None => Qwen4MoeSession::open(Path::new(root), !request.media.is_empty())?,
    };
    let ids = session.generate(&request)?;
    let mut result = serde_json::json!({ "token_ids": ids });
    if let Some(stats) = session.last_dflash2_stats() {
        result["dflash2"] = serde_json::json!(stats);
    }
    println!("{result}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
