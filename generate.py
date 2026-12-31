#!/usr/bin/env python3
"""
generate.py
Stable Diffusion (DreamShaper 8 + SD-VAE) を用いたローカル完結型の単一画像生成スクリプト。
configs/task.json に記述された「絵の設計書」および実行設定を読み込み、1枚の画像を生成します。
コマンドライン引数は使用しません。
"""

import gc
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# パス・デフォルト定義
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "configs" / "task.json"

DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_MODEL_ID = "Lykon/dreamshaper-8"
DEFAULT_VAE_ID = "stabilityai/sd-vae-ft-mse"
VALID_DEVICES = ("auto", "cuda", "cpu")


def _is_negative_key(key: str) -> bool:
    """キー名がネガティブプロンプト用かどうかを判定する"""
    lower = key.lower()
    return lower == "negative" or lower.startswith("negative_") or lower.endswith("_negative")


def collect_prompt_tokens(
    node: Any,
    positive_tokens: List[str],
    negative_tokens: List[str],
    is_negative: bool = False,
    path: str = "design",
) -> None:
    """
    設計書ノードを再帰的に走査し、ポジティブ／ネガティブのトークンを記述順に収集する。
    - '_' で始まるキーは人間用メモ・注釈として無視
    - 'negative', 'negative_*', '*_negative' キー配下はネガティブプロンプトへ振り分け
    - 文字列・文字列配列・ネストされたオブジェクトを柔軟にサポート
    """
    if node is None:
        return

    if isinstance(node, str):
        token = node.strip()
        if token:
            if is_negative:
                negative_tokens.append(token)
            else:
                positive_tokens.append(token)
        return

    if isinstance(node, list):
        for idx, item in enumerate(node):
            collect_prompt_tokens(
                item,
                positive_tokens,
                negative_tokens,
                is_negative=is_negative,
                path=f"{path}[{idx}]",
            )
        return

    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                raise ValueError(f"Expected string key at '{path}', got {type(key).__name__}.")
            if key.startswith("_"):
                continue
            next_is_negative = is_negative or _is_negative_key(key)
            collect_prompt_tokens(
                value,
                positive_tokens,
                negative_tokens,
                is_negative=next_is_negative,
                path=f"{path}.{key}",
            )
        return

    raise ValueError(
        f"Unsupported value type at '{path}': expected string, list, object, or null, got {type(node).__name__}."
    )


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"'{field_name}' must be a positive integer, got {value!r}.")
    return value


def _validate_non_negative_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"'{field_name}' must be a non-negative number, got {value!r}.")
    return float(value)


def _validate_seed(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'generation.seed' must be an integer (-1 for random) or null, got {value!r}.")
    if value == -1:
        return None
    if value < 0:
        raise ValueError(f"'generation.seed' must be >= 0 or -1 for random, got {value!r}.")
    return value


def resolve_seed(seed: Optional[int]) -> Tuple[int, bool]:
    """シード値を解決する。未指定/ランダム時は実シードを発番して返す。"""
    if seed is None:
        return random.SystemRandom().randrange(0, 2**32), True
    return seed, False


def parse_task_config(raw_data: Any) -> Dict[str, Any]:
    """
    configs/task.json の内容を検証し、単一画像生成用の正規化済み設定を返す。
    """
    if isinstance(raw_data, list) or (isinstance(raw_data, dict) and "tasks" in raw_data):
        raise ValueError(
            "Multiple-task format is no longer supported. "
            "Define a single image configuration (runtime / generation / design) in configs/task.json."
        )

    if not isinstance(raw_data, dict):
        raise ValueError("Invalid JSON format. Top-level value must be a JSON object.")

    # runtime セクションの解析
    runtime_raw = raw_data.get("runtime", {})
    if runtime_raw is None:
        runtime_raw = {}
    if not isinstance(runtime_raw, dict):
        raise ValueError("'runtime' section must be a JSON object.")

    device = runtime_raw.get("device", "auto")
    if device not in VALID_DEVICES:
        raise ValueError(f"'runtime.device' must be one of {VALID_DEVICES}, got {device!r}.")

    output_dir_raw = runtime_raw.get("output_dir", DEFAULT_OUTPUT_DIR)
    if not isinstance(output_dir_raw, str) or not output_dir_raw.strip():
        raise ValueError("'runtime.output_dir' must be a non-empty string.")
    output_dir_path = Path(output_dir_raw.strip())
    if not output_dir_path.is_absolute():
        output_dir_path = BASE_DIR / output_dir_path

    output_file_raw = runtime_raw.get("output_file")
    if output_file_raw is None:
        output_file: Optional[str] = None
    elif isinstance(output_file_raw, str):
        output_file = output_file_raw.strip() or None
    else:
        raise ValueError("'runtime.output_file' must be a string or null.")

    model_id_raw = runtime_raw.get("model_id", DEFAULT_MODEL_ID)
    if not isinstance(model_id_raw, str) or not model_id_raw.strip():
        raise ValueError("'runtime.model_id' must be a non-empty string.")
    model_id = model_id_raw.strip()

    if "vae_id" in runtime_raw:
        vae_id_raw = runtime_raw["vae_id"]
        if vae_id_raw is None:
            vae_id: Optional[str] = None
        elif isinstance(vae_id_raw, str):
            vae_id = vae_id_raw.strip() or None
        else:
            raise ValueError("'runtime.vae_id' must be a string or null.")
    else:
        vae_id = DEFAULT_VAE_ID

    # generation セクションの解析
    generation_raw = raw_data.get("generation", {})
    if generation_raw is None:
        generation_raw = {}
    if not isinstance(generation_raw, dict):
        raise ValueError("'generation' section must be a JSON object.")

    width = _validate_positive_int(generation_raw.get("width", 512), "generation.width")
    height = _validate_positive_int(generation_raw.get("height", 912), "generation.height")
    steps = _validate_positive_int(generation_raw.get("steps", 28), "generation.steps")
    guidance_scale = _validate_non_negative_number(
        generation_raw.get("guidance_scale", 8.0),
        "generation.guidance_scale",
    )
    seed = _validate_seed(generation_raw.get("seed", -1))

    # design セクションおよびフラット形式プロンプトの収集
    positive_tokens: List[str] = []
    negative_tokens: List[str] = []

    if "design" in raw_data and raw_data["design"] is not None:
        collect_prompt_tokens(raw_data["design"], positive_tokens, negative_tokens, is_negative=False, path="design")

    if "prompt" in raw_data and raw_data["prompt"] is not None:
        collect_prompt_tokens(raw_data["prompt"], positive_tokens, negative_tokens, is_negative=False, path="prompt")

    if "negative_prompt" in raw_data and raw_data["negative_prompt"] is not None:
        collect_prompt_tokens(
            raw_data["negative_prompt"],
            positive_tokens,
            negative_tokens,
            is_negative=True,
            path="negative_prompt",
        )

    if not positive_tokens:
        raise ValueError("No positive prompt found. Define prompts under 'design' (or 'prompt').")

    return {
        "runtime": {
            "device": device,
            "output_dir": output_dir_path,
            "output_file": output_file,
            "model_id": model_id,
            "vae_id": vae_id,
        },
        "generation": {
            "width": width,
            "height": height,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
        },
        "prompt": ", ".join(positive_tokens),
        "negative_prompt": ", ".join(negative_tokens) if negative_tokens else None,
    }


def main() -> None:
    if len(sys.argv) > 1:
        print("[Error] generate.py does not accept command-line arguments.", file=sys.stderr)
        print(f"Edit '{CONFIG_PATH}' and run:\n  python generate.py", file=sys.stderr)
        sys.exit(1)

    if not CONFIG_PATH.is_file():
        print(f"[Error] Configuration file '{CONFIG_PATH}' does not exist.", file=sys.stderr)
        print("Please create configs/task.json before running generate.py.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading configuration from: {CONFIG_PATH}")
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            raw_config = json.load(f)
        config = parse_task_config(raw_config)
    except Exception as e:
        print(f"[Error] Failed to load or parse '{CONFIG_PATH}': {e}", file=sys.stderr)
        sys.exit(1)

    runtime = config["runtime"]
    generation = config["generation"]
    actual_seed, is_random_seed = resolve_seed(generation["seed"])

    output_filename = runtime["output_file"] or f"image_seed{actual_seed}.png"
    save_path = runtime["output_dir"] / output_filename

    print("\n--- Generation Settings ---")
    print(f"Model      : {runtime['model_id']}")
    print(f"VAE        : {runtime['vae_id'] or '(built-in)'}")
    print(
        f"Parameters : {generation['width']}x{generation['height']} | "
        f"Steps: {generation['steps']} | Scale: {generation['guidance_scale']} | "
        f"Seed: {actual_seed}{' (random)' if is_random_seed else ''}"
    )
    print(f"Output     : {save_path}")
    print(f"\nPositive Prompt:\n  {config['prompt']}")
    print(f"\nNegative Prompt:\n  {config['negative_prompt'] or '(none)'}")
    print("---------------------------\n")

    # 完全にローカルキャッシュ・ローカルファイルのみを参照するようオフラインモードを設定
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler, StableDiffusionPipeline

    # デバイスおよびデータ型の決定
    if runtime["device"] == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = runtime["device"]

    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Execution Device : {device.upper()} (dtype: {dtype})")
    print("Model Mode       : Strictly Local Cache Only (Offline Mode)")

    try:
        vae = None
        if runtime["vae_id"]:
            print(f"Loading VAE ({runtime['vae_id']})...")
            vae = AutoencoderKL.from_pretrained(
                runtime["vae_id"],
                torch_dtype=dtype,
                local_files_only=True,
            )

        print(f"Loading Pipeline ({runtime['model_id']})...")
        pipeline_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "safety_checker": None,
            "local_files_only": True,
        }
        if vae is not None:
            pipeline_kwargs["vae"] = vae

        pipe = StableDiffusionPipeline.from_pretrained(
            runtime["model_id"],
            **pipeline_kwargs,
        )
    except Exception as e:
        print(f"\n[Error] Failed to load local model: {e}", file=sys.stderr)
        print("\nThe required model or VAE is not cached locally.", file=sys.stderr)
        print("Please download models first by running:\n  python download_models.py", file=sys.stderr)
        sys.exit(1)

    # アニメ調生成に適した Euler a サンプラーを適用
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    pipe.to(device)

    print("\nGenerating image...")
    generator = torch.Generator(device).manual_seed(actual_seed)

    image = pipe(
        prompt=config["prompt"],
        negative_prompt=config["negative_prompt"],
        width=generation["width"],
        height=generation["height"],
        num_inference_steps=generation["steps"],
        guidance_scale=generation["guidance_scale"],
        generator=generator,
    ).images[0]

    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)

    # メモリ解放
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"\n✓ Image generated successfully -> {save_path} (seed: {actual_seed})")


if __name__ == "__main__":
    main()
