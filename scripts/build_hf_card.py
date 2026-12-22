"""Builds huggingface/README.md, the page at https://huggingface.co/neilonix88/DuplexTurn, from README.md.

The two pages say the same thing. Hugging Face also needs a block of settings at the top, which GitHub would show as a
table, and its readers want to know what the files are. Never upload README.md itself: the settings would be lost.

    python scripts/build_hf_card.py            # write huggingface/README.md
    python scripts/build_hf_card.py --check    # fail if it's out of date
    python scripts/build_hf_card.py --upload   # write it, then publish it (needs `hf auth login`)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "neilonix88/DuplexTurn"

SETTINGS = """---
license: apache-2.0
language: [ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh]
pipeline_tag: audio-classification
tags:
- turn-taking
- turn-detection
- end-of-turn
- barge-in
- voice-activity-projection
- acoustic-echo-cancellation
- jepa
- world-model
- voice-agents
- full-duplex
- pipecat
- livekit
- multilingual
- voxtral
- qwen3-asr
- whisper
- onnx
---

"""

FILES = """## What's in this repo

| Model | File | Size |
|---|---|---|
| Nano, turn ends | `weights/duplexturn-nano/onnx/duplexturn_nano_v21_eou_int8.onnx` | 21.0 MB |
| Nano, turn ends and interruptions | `weights/duplexturn-nano/onnx/duplexturn_nano_v21_duplex_int8.onnx` | 24.4 MB |
| Small | `weights/duplexturn-small-v2/model.safetensors` | 1.78 GB |
| Large | `weights/duplexturn-large-v2/model.safetensors` | 4.29 GB |
| Ultra | `weights/duplexturn-ultra-v2/adapter.safetensors` | 745 MB |

The code above downloads the right one for you. The other folders in `weights/` hold earlier versions. Checksums are in the [model card](https://duplexturn.ai/model-card/).

"""


CODE_BADGE = """  <a href="https://github.com/rittim/DuplexTurn"><img src="https://img.shields.io/badge/code-github-F58142?labelColor=172246" alt="Code on GitHub"></a>
"""


def build() -> str:
    body = (ROOT / "README.md").read_text(encoding="utf-8")
    # Hugging Face lists every arXiv paper a page links to under "Papers for DuplexTurn". The ones we mention are other
    # people's, and one is only there to say it's unrelated, so here they're named without a link.
    body = re.sub(r"\[([^\]]+)\]\(https://arxiv\.org/[^)]*\)", r"\1", body)
    assert "arxiv" not in body.lower(), "an arXiv link is left, and Hugging Face would list it as a DuplexTurn paper"
    # The weights are already here, and the page shows the languages itself. Point to the code instead.
    body, weights = re.subn(r'  <a href="https://huggingface\.co/neilonix88/DuplexTurn"><img [^>]*></a>\n', CODE_BADGE, body)
    body, languages = re.subn(r'  <img src="[^"]*badge/languages[^>]*>\n', "", body)
    assert (weights, languages) == (1, 1), "the badges at the top of README.md have changed"
    marker = "## How it ignores the echo\n"
    assert body.count(marker) == 1, f"README.md needs exactly one {marker.strip()!r} heading"
    return SETTINGS + body.replace(marker, FILES + marker)


def main() -> None:
    target, card = ROOT / "huggingface" / "README.md", build()
    if "--check" in sys.argv:
        if not target.exists() or target.read_text(encoding="utf-8") != card:
            sys.exit("huggingface/README.md is out of date: run python scripts/build_hf_card.py")
        return print("huggingface/README.md matches README.md")
    target.parent.mkdir(exist_ok=True)
    target.write_text(card, encoding="utf-8")
    print(f"wrote {target.relative_to(ROOT)}")
    if "--upload" in sys.argv:
        from huggingface_hub import HfApi

        print(HfApi().upload_file(path_or_fileobj=str(target), path_in_repo="README.md", repo_id=REPO, commit_message="A friendlier model page"))


if __name__ == "__main__":
    main()
