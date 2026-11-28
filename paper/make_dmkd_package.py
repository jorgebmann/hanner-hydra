"""Build the DMKD submission package from main-dmkd.tex.

Springer's submission systems handle subfolders badly, so the package is flat: one .tex file with
sections/, tables/ and figures/*.tex inlined, the figure PDFs next to it, the Springer
class and style, references.bib and the .bbl built by Tectonic.

    cd paper && python make_dmkd_package.py

writes hanner-hydra-dmkd-submission.zip and hanner-hydra-dmkd.pdf (both git-ignored).
Needs tectonic.
"""

import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "hanner-hydra-dmkd"
COPY = ["sn-jnl.cls", "sn-basic.bst", "references.bib"]


def inline(text: str) -> str:
    # TeX ends an \input file with its last line's end-of-line (a space) and continues with
    # the rest of the calling line, so the content goes in without its final newline.
    return re.sub(
        r"\\input\{([^}]+)\}",
        lambda m: inline((HERE / f"{m.group(1)}.tex").read_text()).rstrip("\n"),
        text,
    )


def main() -> None:
    tex = inline((HERE / "main-dmkd.tex").read_text())
    # Springer asks for figure files named by figure number (Fig2.pdf, ...): number the
    # figure environments in order and rename the graphics inside each.
    graphics: dict[str, str] = {}
    figures = re.findall(r"(?s)\\begin\{figure\*?\}.*?\\end\{figure\*?\}", tex)
    for number, body in enumerate(figures, start=1):
        files = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", body)
        for i, g in enumerate(files):
            suffix = "abcdefghij"[i] if len(files) > 1 else ""
            graphics[g] = f"Fig{number}{suffix}"
    for g, new in graphics.items():
        tex = tex.replace(f"{{{g}}}", f"{{{new}}}")
    if "figures/" in re.sub(r"%.*", "", tex):
        raise SystemExit("a figures/ path is left in the flattened source")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / f"{NAME}.tex").write_text(tex)
        for f in COPY:
            shutil.copy(HERE / f, out)
        for g, new in graphics.items():
            shutil.copy(HERE / f"{g}.pdf", out / f"{new}.pdf")
        subprocess.run(
            ["tectonic", "--keep-intermediates", f"{NAME}.tex"],
            cwd=out,
            check=True,
            capture_output=True,
        )
        shutil.copy(out / f"{NAME}.pdf", HERE / f"{NAME}.pdf")
        files = [f"{NAME}.tex", f"{NAME}.bbl", *COPY, *(f"{new}.pdf" for new in graphics.values())]
        with zipfile.ZipFile(HERE / f"{NAME}-submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(out / f, f)
    print(f"{NAME}-submission.zip: {', '.join(files)}")


if __name__ == "__main__":
    main()
