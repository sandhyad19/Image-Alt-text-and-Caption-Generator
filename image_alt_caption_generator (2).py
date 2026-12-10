#!/usr/bin/env python3
"""
Image Alt-text and Caption Generator
------------------------------------
Generates (1) a short, accessibility-friendly ALT TEXT and
(2) a longer, descriptive CAPTION for one image or a whole folder of images,
using the BLIP image-captioning model from Hugging Face.

Install:
    pip install torch transformers pillow

Usage:
    python image_alt_caption_generator.py photo.jpg
    python image_alt_caption_generator.py ./images --out results --formats json csv html
    python image_alt_caption_generator.py ./images --recursive --device cpu
"""

import argparse
import csv
import json
import re
import sys
from html import escape
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from transformers import BlipForConditionalGeneration, BlipProcessor

MODEL_NAME = "Salesforce/blip-image-captioning-base"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"}
ALT_MAX_CHARS = 125  # common accessibility guideline for alt text length


# --------------------------------------------------------------------------
# Text clean-up helpers
# --------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalise raw model output."""
    text = text.strip()
    text = re.sub(r"\b(arafed|araffe)\b", "", text, flags=re.I)  # known BLIP artifact
    text = re.sub(r"^(an? )?(image|picture|photo|photograph) of\s+", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    # Remove immediately repeated words ("a a dog dog" -> "a dog")
    text = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text, flags=re.I)
    return text


def to_sentence(text: str) -> str:
    """Capitalise and end with a full stop."""
    if not text:
        return text
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def make_alt_text(raw: str, max_chars: int = ALT_MAX_CHARS) -> str:
    """Short alt text: concise, no trailing period needed, within the limit."""
    alt = clean_text(raw)
    alt = alt[0].upper() + alt[1:] if alt else alt
    if len(alt) > max_chars:
        alt = alt[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return alt.rstrip(".")


def make_caption(raw: str) -> str:
    """Longer caption: a complete, polished sentence."""
    return to_sentence(clean_text(raw))


# --------------------------------------------------------------------------
# Model wrapper
# --------------------------------------------------------------------------
class ImageDescriber:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading model '{model_name}' on {self.device} ...", file=sys.stderr)
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def _generate(self, image: Image.Image, prompt: str | None, **gen_kwargs) -> str:
        if prompt:
            inputs = self.processor(image, prompt, return_tensors="pt")
        else:
            inputs = self.processor(image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model.generate(**inputs, **gen_kwargs)
        return self.processor.decode(out[0], skip_special_tokens=True)

    def describe(self, image_path: Path) -> dict:
        image = Image.open(image_path).convert("RGB")

        # Short, to-the-point description -> alt text
        alt_raw = self._generate(
            image, None, num_beams=5, max_new_tokens=30, min_new_tokens=5
        )

        # Longer, richer description -> caption
        caption_raw = self._generate(
            image,
            "a photograph of",  # conditional prompt nudges toward fuller scenes
            num_beams=5,
            max_new_tokens=60,
            min_new_tokens=20,
            repetition_penalty=1.5,
            no_repeat_ngram_size=3,
        )

        return {
            "file": str(image_path),
            "alt_text": make_alt_text(alt_raw),
            "caption": make_caption(caption_raw),
        }


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------
def find_images(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path]
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in path.glob(pattern) if p.suffix.lower() in IMAGE_EXTS)


def save_json(results: list[dict], out: Path) -> None:
    out.with_suffix(".json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_csv(results: list[dict], out: Path) -> None:
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "alt_text", "caption"])
        writer.writeheader()
        writer.writerows(results)


def save_html(results: list[dict], out: Path) -> None:
    """Ready-to-paste <figure> snippets with alt text and <figcaption>."""
    blocks = []
    for r in results:
        blocks.append(
            "  <figure>\n"
            f'    <img src="{escape(r["file"])}" alt="{escape(r["alt_text"], quote=True)}">\n'
            f'    <figcaption>{escape(r["caption"])}</figcaption>\n'
            "  </figure>"
        )
    html = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<title>Image gallery</title>\n"
        "<style>figure{max-width:420px;margin:1.5rem}img{max-width:100%}"
        "figcaption{font-size:.9rem;color:#444}</style>\n</head>\n<body>\n"
        + "\n".join(blocks)
        + "\n</body>\n</html>\n"
    )
    out.with_suffix(".html").write_text(html, encoding="utf-8")


SAVERS = {"json": save_json, "csv": save_csv, "html": save_html}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate alt text and captions for images.")
    parser.add_argument("path", type=Path, help="Image file or folder of images")
    parser.add_argument("--out", type=Path, default=Path("image_descriptions"),
                        help="Output file name without extension (default: image_descriptions)")
    parser.add_argument("--formats", nargs="+", choices=SAVERS.keys(), default=["json"],
                        help="Output formats (default: json)")
    parser.add_argument("--recursive", action="store_true", help="Search sub-folders too")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None,
                        help="Force a device (default: auto-detect)")
    parser.add_argument("--model", default=MODEL_NAME,
                        help=f"Hugging Face model (default: {MODEL_NAME})")
    args = parser.parse_args()

    if not args.path.exists():
        sys.exit(f"Error: '{args.path}' does not exist.")

    images = find_images(args.path, args.recursive)
    if not images:
        sys.exit("No supported images found.")

    describer = ImageDescriber(args.model, args.device)

    results = []
    for i, img_path in enumerate(images, 1):
        try:
            result = describer.describe(img_path)
        except (UnidentifiedImageError, OSError) as e:
            print(f"[{i}/{len(images)}] Skipped {img_path.name}: {e}", file=sys.stderr)
            continue
        results.append(result)
        print(f"[{i}/{len(images)}] {img_path.name}")
        print(f"   ALT    : {result['alt_text']}")
        print(f"   CAPTION: {result['caption']}\n")

    if not results:
        sys.exit("No images could be processed.")

    for fmt in args.formats:
        SAVERS[fmt](results, args.out)
        print(f"Saved {args.out.with_suffix('.' + fmt)}")


if __name__ == "__main__":
    main()
