from __future__ import annotations

import os
from pathlib import Path

try:
    import win32com.client  # type: ignore
except ImportError:
    win32com = None  # handled at runtime


def make_pdf_folder_name(name: str) -> str:
    """Append ' PDF' to a folder name (avoid double suffix)."""
    return name if name.endswith(" PDF") else f"{name} PDF"


def build_dest_path(
    source_root: Path,
    dest_root: Path,
    current_dir: Path,
    *,
    append_pdf_to_folder_names: bool,
) -> Path:
    """
    Map a directory under source_root to the corresponding directory under dest_root.
    If append_pdf_to_folder_names=True, every folder name gets ' PDF' appended.
    """
    rel = current_dir.relative_to(source_root)
    if rel == Path("."):
        return dest_root

    parts = list(rel.parts)
    if append_pdf_to_folder_names:
        parts = [make_pdf_folder_name(p) for p in parts]
    return dest_root.joinpath(*parts)


def convert_docx_tree_to_pdfs(
    *,
    source_root: str | Path,
    dest_root: str | Path | None = None,
    append_pdf_to_folder_names: bool = True,
    skip_existing: bool = True,
    verbose: bool = True,
) -> Path:
    """
    Convert all .docx under source_root to PDFs using Microsoft Word (pywin32).

    - If dest_root is None, output goes to a sibling folder:
        <source_root_name> PDF  (avoids double ' PDF')
    - If append_pdf_to_folder_names=True, subfolders also get ' PDF' appended,
      matching your older converter behavior.

    Returns: Path to the destination root containing PDFs.
    """
    src_root = Path(source_root).resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"source_root does not exist or is not a dir: {src_root}")

    # Default destination root
    if dest_root is None:
        parent = src_root.parent
        dest_root_path = parent / make_pdf_folder_name(src_root.name)
    else:
        dest_root_path = Path(dest_root).resolve()

    dest_root_path.mkdir(parents=True, exist_ok=True)

    if win32com is None:
        raise ImportError(
            "DOCX->PDF conversion requires pywin32 + Microsoft Word.\n"
            "Install: pip install pywin32\n"
            "Also ensure Microsoft Word is installed on this machine."
        )

    # Start Word (hidden)
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0  # suppress dialogs
    wdFormatPDF = 17

    converted = 0
    try:
        for dirpath, _, filenames in os.walk(src_root):
            cur_dir = Path(dirpath)

            dest_dir = build_dest_path(
                src_root,
                dest_root_path,
                cur_dir,
                append_pdf_to_folder_names=append_pdf_to_folder_names,
            )
            dest_dir.mkdir(parents=True, exist_ok=True)

            for filename in filenames:
                if not filename.lower().endswith(".docx"):
                    continue
                if filename.startswith("~$"):
                    continue  # Word temp/lock file

                src_file = (cur_dir / filename).resolve()
                pdf_name = Path(filename).with_suffix(".pdf").name
                dest_file = (dest_dir / pdf_name).resolve()

                if skip_existing and dest_file.exists():
                    if verbose:
                        print(f"[docx->pdf] exists, skipping: {dest_file}")
                    continue

                if verbose:
                    print(f"[docx->pdf] {src_file}\n           -> {dest_file}")

                doc = word.Documents.Open(str(src_file))
                try:
                    doc.SaveAs(str(dest_file), FileFormat=wdFormatPDF)
                    converted += 1
                finally:
                    doc.Close(False)
    finally:
        word.Quit()

    if verbose:
        print(f"[docx->pdf] done. PDFs written: {converted}  (root: {dest_root_path})")

    return dest_root_path


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True, help="Root folder containing .docx files (recursive).")
    ap.add_argument("--dest-root", default=None, help="Destination root for PDFs (optional).")
    ap.add_argument(
        "--no-folder-suffix",
        action="store_true",
        help="Do NOT append ' PDF' to folder names in the destination tree.",
    )
    ap.add_argument("--no-skip", action="store_true", help="Do NOT skip PDFs that already exist.")
    ap.add_argument("--quiet", action="store_true", help="Reduce logging.")
    args = ap.parse_args()

    convert_docx_tree_to_pdfs(
        source_root=args.source_root,
        dest_root=args.dest_root,
        append_pdf_to_folder_names=(not args.no_folder_suffix),
        skip_existing=(not args.no_skip),
        verbose=(not args.quiet),
    )


if __name__ == "__main__":
    _cli()