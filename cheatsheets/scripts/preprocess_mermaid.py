#!/usr/bin/env python3
"""
Pre-process a Markdown file by rendering every ```mermaid block to a PNG
using mmdc, then replacing the fence with an image reference.

Usage:
    python3 cheatsheets/scripts/preprocess_mermaid.py <input.md> <output.md> <temp_dir>
"""

import os
import re
import subprocess
import sys


def render_mermaid_blocks(input_path: str, output_path: str, temp_dir: str) -> None:
    with open(input_path, encoding="utf-8") as f:
        content = f.read()

    counter = [0]

    def replace_block(match: re.Match) -> str:
        counter[0] += 1
        diagram_source = match.group(1).strip()
        mmd_path = os.path.join(temp_dir, f"diagram_{counter[0]}.mmd")
        png_path = os.path.join(temp_dir, f"diagram_{counter[0]}.png")

        with open(mmd_path, "w", encoding="utf-8") as f:
            f.write(diagram_source)

        subprocess.run(
            [
                "mmdc",
                "-i", mmd_path,
                "-o", png_path,
                "-b", "white",
                "--width", "1200",
            ],
            check=True,
            capture_output=True,
        )
        return f"![Diagram {counter[0]}]({png_path})"

    processed = re.sub(
        r"```mermaid\n(.*?)```",
        replace_block,
        content,
        flags=re.DOTALL,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(processed)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <input.md> <output.md> <temp_dir>", file=sys.stderr)
        sys.exit(1)
    render_mermaid_blocks(sys.argv[1], sys.argv[2], sys.argv[3])
