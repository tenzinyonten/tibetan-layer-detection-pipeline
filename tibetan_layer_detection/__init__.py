"""tibetan_layer_detection -- detect Tsawa, Sabche, Chapter, Quotation and
Yigchung layers in Tibetan text with per-layer mmBERT models.

Simple API:

    from tibetan_layer_detection import detect
    result = detect("book.txt", layers=["all"])
    result["layers"]["sabche"]   # [{"start": ..., "end": ..., "confidence": ..., "review_needed": ...}, ...]

For the full three-stage pipeline (preprocess / infer / postprocess) with
checkpointing across a large batch, use the console scripts (tibetan-detect,
or the three stages individually: tibetan-preprocess, tibetan-infer,
tibetan-postprocess) instead -- this function runs all three in one process
with no checkpointing, which is right for one book or a handful, not for a
batch you might need to resume.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from . import infer as _infer
from . import postprocess as _postprocess
from . import preprocess as _preprocess
from . import stage_args as _args
from .layer_config import LAYERS

__all__ = ["detect", "LAYERS"]
__version__ = "0.1.0"

_RESULT_EXCLUDE = {"_batch_summary.json"}


def detect(path, layers="all", *, out_dir=None, device=None, review_threshold: float = 0.7,
          write_json: bool = False, write_html: bool = False, write_opf: bool = False,
          on_stage=None, title_model: str | None = None, author_model: str | None = None,
          title_author_opf: bool = False, author_span: str = "last",
          title_author_review_threshold: float | None = None, text_form: str = "line"):
    """Run the full three-stage pipeline in-process and return the result(s).

    path: a single text file, or a folder (a mix of .txt files and/or raw
        OpenPecha book folders -- same discovery rule as the CLI's --dir:
        flat *.txt plus any base/v001.txt found at any depth).
    layers: a list of layer names from tibetan_layer_detection.LAYERS
        (e.g. ["tsawa", "sabche"]), or "all" / ["all"] (the default) for
        every configured layer.
    out_dir: where the pipeline's intermediate and final files are written.
        If not given, a temporary directory is used and removed before this
        function returns -- fine when you only want the returned Python
        objects. If you also pass write_json/write_html/write_opf, out_dir
        defaults to "results" in the current directory instead of a
        temp dir, since those files need somewhere to persist.
    device: "cuda" or "cpu"; defaults to cuda if available.
    review_threshold: a span with confidence below this is flagged
        review_needed in the returned data (and in a persisted JSON file,
        if write_json=True).
    author_span: "last" (default) or "first": which author span to keep when the
        author model finds several. First suits whole books, where the gold author
        is on the title page.
    title_model / author_model: Hugging Face repo (or local folder) per field;
        default is BDRC/Bo-Title-Detection and BDRC/Bo-Author-Detection
        (private; each needs HF_TOKEN or a stored login; one forward pass per
        model). The joint Yontenn/mmbert-title-author-run2 also works.
    text_form: "line" (default, the BDRC models), "flat" (the models fine-tuned on text with no
        line breaks, for the layers that have one) or "auto" (per book: flat models when the book
        has no line breaks). See layer_config.pick_repo.
    title_author_opf: with write_opf, also write title and author as the
        OpenPecha layers BookTitle.yml and Author.yml (off by default); needs
        write_opf. title_author_review_threshold: a confidence below this
        flags a title/author span review_needed (default: review_threshold).
    write_json / write_html / write_opf: also persist Stage 3's JSON/HTML/
        .opf files under out_dir (see the tibetan-postprocess console
        script's --help for what each one is). A JSON pass always runs
        internally regardless -- it's how this function builds its return
        value -- but the per-book .json files are deleted afterward unless
        write_json=True.
    on_stage: optional callback(stage: str, meta: dict), called before each
        stage starts -- stage is one of "preprocess", "infer", "postprocess",
        "complete"; meta holds "book_ids" (the list of book ids discovered by
        Stage 1, available from the "infer" call onward; empty for
        "preprocess", since Stage 1 hasn't run yet). Added so a caller (e.g.
        a Celery task) can report per-stage progress without this function
        itself depending on Celery or any other job-queue library -- detect()
        has no idea what, if anything, is calling it.

    Returns: one book's result dict ({"book_id", "text_length", "layers",
        and "errors" if there were any}) if `path` is a single file, or a
        list of such dicts (one per book found) if `path` is a directory.
    """
    layer_names = list(LAYERS) if layers in ("all", ["all"]) else list(layers)
    device = device or ("cuda" if _infer._has_cuda() else "cpu")

    def _notify(stage, book_ids=()):
        if on_stage is not None:
            on_stage(stage, {"book_ids": list(book_ids)})

    use_temp_dir = out_dir is None and not (write_json or write_html or write_opf)
    tmp = None
    try:
        if use_temp_dir:
            tmp = tempfile.TemporaryDirectory(prefix="tibetan_layer_detection_")
            base = Path(tmp.name)
        else:
            base = Path(out_dir) if out_dir is not None else Path("results")
        pre_dir, pred_dir, stage3_dir = base / "preprocessed", base / "predictions", base / "output"

        _notify("preprocess")
        _preprocess.main(["--input", str(path), "--out", str(pre_dir)])
        book_ids = [json.loads(fp.read_text(encoding="utf-8"))["book_id"]
                   for fp in sorted(pre_dir.glob("*.json"))]

        _notify("infer", book_ids)
        infer_argv = _args.infer_args(pre_dir, pred_dir, layers=layer_names, device=device,
                                      author_span=author_span, title_model=title_model,
                                      author_model=author_model, text_form=text_form)
        _infer.main(infer_argv)

        _notify("postprocess", book_ids)
        post_argv = _args.postprocess_args(
            pred_dir, pre_dir, stage3_dir, review_threshold=review_threshold,
            title_author_review_threshold=title_author_review_threshold,
            title_author_opf=title_author_opf, json=True, html=write_html, opf=write_opf)
        _postprocess.main(post_argv)

        book_files = [fp for fp in sorted(stage3_dir.glob("*.json"))
                     if fp.name not in _RESULT_EXCLUDE and not fp.name.startswith("run_")]
        results = [json.loads(fp.read_text(encoding="utf-8")) for fp in book_files]
        if not write_json:
            for fp in book_files:
                fp.unlink()
        _notify("complete", book_ids)
    finally:
        if tmp is not None:
            tmp.cleanup()

    if Path(path).is_file():
        return results[0] if results else None
    return results
