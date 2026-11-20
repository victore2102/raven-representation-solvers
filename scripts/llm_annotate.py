"""LLM-assisted annotation of Solver A's perception failures (Victor's decision, 2026-11-19).

Hand-checking all perception failures is too slow (~5 min per item), so a vision-capable LLM (Claude) acts as
the hand coder. It is a **blind annotator**: it sees the 16 crops of an item (enlarged) and what automatic
perception read for each crop, and corrects readings that are clearly wrong by eye. It never sees the
structure code, the rules, which validation checks failed, or the correct answer, so it cannot "fix" values to
make a rule hold. Its corrections go to annotations/llm_overrides.csv; Victor's hand corrections
(annotations/extraction_overrides.csv) always take precedence.

Sets of items (--set):
  failing      every item whose automatic perception fails a validation check (results/extraction_checks.csv)
  human        the items Victor reviewed by hand (agreement check: LLM vs Victor)
  controls     20 random items whose perception PASSES every check (false-correction check; never applied)

Backends (--backend):
  cli   (default) the Claude Code CLI (`claude -p`), using the same login/subscription as your Claude Code
        sessions; no API key; counts against the plan's usage limits. Each item is a fresh headless session
        in an empty temporary folder that may only Read its two images (blind: no access to the project).
  api   the Anthropic API via the Python SDK (needs ANTHROPIC_API_KEY; billed per token).

Usage (repo root, raven env):
  python scripts/llm_annotate.py --set human --dry-run     # show the prompt for one item, no API call
  python scripts/llm_annotate.py --set human               # agreement with Victor's 6 reviewed items
  python scripts/llm_annotate.py --set controls            # false-correction rate on passing items
  python scripts/llm_annotate.py --set failing             # annotate all failing items (resumable)
  python scripts/llm_annotate.py --report                  # summarize: agreement, controls, pass rates

API backend only: put `ANTHROPIC_API_KEY=sk-ant-...` in a `.env` file at the repo root (gitignored).
"""
import argparse
import base64
import concurrent.futures as cf
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from extract_a import PROGRESSION, SAME, describe_item  # noqa: E402
from items import items_table, load_item  # noqa: E402
from overrides import LLM_OVERRIDES, OVERRIDES, describe_item_fixed, load_overrides  # noqa: E402
from validate_extraction import validate_extractor  # noqa: E402

ANN = ROOT / "annotations"
LOG = ANN / "llm_log.jsonl"
MODEL = "claude-opus-5-5"
SCALE = 4                                   # crops shown at 400 x 400 px so 6-8 px shapes are visible
CROPS = [f"c{i}" for i in range(8)] + [f"o{i}" for i in range(1, 9)]
SHAPES = ["ellipse", "rectangle", "triangle", "tee", "diamond", "trapezoid"]
FILLS = {255: "white", 229: "light gray", 211: "light gray (a shade darker)", 178: "medium gray", 118: "dark gray", 64: "black"}
APPLY_CONFIDENCE = {"high", "medium"}

SYSTEM = """You are a careful visual annotator. You check what an automatic computer-vision system read from \
small black-and-white geometric drawings, and you correct readings that are clearly wrong when you look at \
the picture. You annotate each picture on its own visual evidence.

Each picture (a "crop") contains one or more copies of a single object. Every copy in a crop is identical. \
The vocabulary is fixed:
- shape: ellipse (includes circles), rectangle (includes squares), triangle (isosceles), tee (a T shape: a \
crossbar on a stem), diamond (a kite: four sides, the two side corners sit ABOVE the middle, so the bottom \
half is longer), trapezoid (four sides, one pair parallel, one parallel side longer).
- rotation: degrees CLOCKWISE from the upright drawing, in steps of 45 (0, 45, 90, ... 315). Upright means: \
triangle apex pointing up; tee crossbar on top; trapezoid long side at the bottom; diamond (kite) long half \
pointing down. Ellipses and rectangles only use 0, 45, 90, 135 (0 = long axis vertical); squares only 0 or 45; \
circles always 0.
- size: the drawing scale. Sizes in these puzzles change in large steps (each step is x0.66), so "the same \
size" is easy to see. To correct a size, never type a number: give "like:<crop>" naming another crop whose \
object is the same size.
- fill: 255 white, 229 light gray, 211 light gray a shade darker, 178 medium gray, 118 dark gray, 64 black \
(the inside of the object, not its black outline).
- number: how many copies of the object are in the crop (1 to 6). Copies that touch each other still count \
separately.

Rules:
1. Correct a reading only when the picture clearly shows it is wrong. If the objects are too small or unclear \
to judge, do not guess: list the crop under unreadable_crops instead.
2. Use confidence "high" when you are sure, "medium" when quite sure, "low" when unsure.
3. Values: shape = one of the shape names; rotation = an integer; size = "like:<crop>"; fill = 255/229/211/\
178/118/64; number = an integer. You may also use "like:<crop>" for any feature to copy another crop's reading.
4. Most readings are correct. An empty corrections list is a perfectly good answer."""

SCHEMA = {
    "type": "object",
    "properties": {
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "crop": {"type": "string", "enum": CROPS},
                    "feature": {"type": "string", "enum": ["shape", "rotation", "size", "fill", "number"]},
                    "value": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason": {"type": "string"},
                },
                "required": ["crop", "feature", "value", "confidence", "reason"],
                "additionalProperties": False,
            },
        },
        "unreadable_crops": {"type": "array", "items": {"type": "string", "enum": CROPS}},
    },
    "required": ["corrections", "unreadable_crops"],
    "additionalProperties": False,
}
FEATURE_NAME = {"rotation": "orientation", "fill": "shading"}     # prompt wording -> perception feature


# ----------------------------------------------------------------------------------------------
# Prompt
# ----------------------------------------------------------------------------------------------

def _png_b64(arr):
    img = Image.fromarray(arr).resize((arr.shape[1] * SCALE, arr.shape[0] * SCALE), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def _reading(d):
    if d.get("shape") is None:
        return "nothing detected"
    k, w, h = d["shape"]
    return (f"shape={k}, rotation={d['orientation'].degrees}, size={d['size']:.2f}, "
            f"fill={d['shading']} ({FILLS.get(d['shading'], '?')}), number={d['number']}")


def build_content(name):
    """User content for one item: per crop, a text label with the automatic reading, then the image.
    Uses AUTOMATIC perception only (no hand corrections), so the LLM's judgment is independent."""
    cells, options = load_item(name)
    cd, od = describe_item(cells, options)
    content = [{"type": "text", "text": (
        "Below are 16 crops from one puzzle (8 'c' crops and 8 'o' crops), each enlarged 4x. For each crop, "
        "the line before the image is what the automatic system read. Check every crop and return your "
        "corrections.")}]
    for crop, arr, d in zip(CROPS, list(cells) + list(options), list(cd) + list(od)):
        content.append({"type": "text", "text": f"Crop {crop}. Automatic reading: {_reading(d)}"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(arr)}})
    return content


# ----------------------------------------------------------------------------------------------
# Calling Claude
# ----------------------------------------------------------------------------------------------

def _client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY") and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    return anthropic.Anthropic(max_retries=4)


def annotate(client, name, effort):
    """One request for one item. Returns the parsed JSON plus usage/stop info."""
    import anthropic
    t0 = time.time()
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": build_content(name)}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                      # rerun on a fallback model if the request is declined
        )
    except anthropic.BadRequestError as e:
        return {"error": f"bad request: {e.message}"}
    except anthropic.AuthenticationError:
        raise SystemExit("Invalid or missing API key. Put ANTHROPIC_API_KEY=... in .env at the repo root.")
    except anthropic.RateLimitError as e:
        return {"error": f"rate limited: {e.message}"}
    except anthropic.APIStatusError as e:
        return {"error": f"API error {e.status_code}: {e.message}"}
    except anthropic.APIConnectionError:
        return {"error": "network error"}
    out = {"stop_reason": resp.stop_reason, "seconds": round(time.time() - t0, 1),
           "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}}
    if resp.stop_reason == "refusal":
        out["error"] = "refused"
        return out
    text = next((b.text for b in resp.content if b.type == "text"), None)
    try:
        out.update(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        out["error"] = "unparseable output"
    return out


# ----------------------------------------------------------------------------------------------
# Claude Code CLI backend (subscription; no API key)
# ----------------------------------------------------------------------------------------------

CLI_SCALE = 3                    # 100 px crops -> 300 px tiles; each sheet stays under ~1,300 px wide


def _sheet(arrs, labels, cols, path):
    """Tile crops (enlarged) with a label strip above each, saved as one PNG."""
    from PIL import ImageDraw, ImageFont
    tile, strip, gap = 100 * CLI_SCALE, 28, 12
    rows = (len(arrs) + cols - 1) // cols
    sheet = Image.new("L", (cols * (tile + gap) + gap, rows * (tile + strip + gap) + gap), 200)
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    for i, (arr, lab) in enumerate(zip(arrs, labels)):
        r, c = divmod(i, cols)
        x, y = gap + c * (tile + gap), gap + r * (tile + strip + gap)
        draw.text((x + 4, y + 2), lab, fill=0, font=font)
        if arr is not None:
            sheet.paste(Image.fromarray(arr).resize((tile, tile), Image.NEAREST), (x, y + strip))
    sheet.save(path)


def annotate_cli(name, model, timeout=600):
    cells, options = load_item(name)
    cd, od = describe_item(cells, options)
    with tempfile.TemporaryDirectory() as tmp:
        m_path, o_path = Path(tmp) / "matrix.png", Path(tmp) / "options.png"
        _sheet(list(cells) + [None], [f"c{i}" for i in range(8)] + ["(blank)"], 3, m_path)
        _sheet(list(options), [f"o{i}" for i in range(1, 9)], 4, o_path)
        readings = "\n".join(f"{crop}: {_reading(d)}" for crop, d in zip(CROPS, list(cd) + list(od)))
        prompt = (f"Read the two images {m_path.name} (crops c0-c7, laid out 3 per row) and {o_path.name} "
                  f"(crops o1-o8, 4 per row) in the current folder. Each crop is enlarged 3x and labelled. "
                  f"Do not read any other file.\n\nAutomatic readings:\n{readings}\n\n"
                  "Check every crop against these readings and return your corrections as JSON.")
        cmd = ["claude", "-p", prompt, "--output-format", "json", "--json-schema", json.dumps(SCHEMA),
               "--system-prompt", SYSTEM, "--allowedTools", "Read", "--disallowedTools",
               "Bash,Edit,Write,Glob,Grep,WebFetch,WebSearch,Agent"]
        if model:
            cmd += ["--model", model]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
    out = {"seconds": round(time.time() - t0, 1)}
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {**out, "error": f"cli output not JSON (exit {proc.returncode}): {proc.stderr[-300:] or proc.stdout[-300:]}"}
    out["usage"] = {k: res.get("usage", {}).get(k, 0) for k in ("input_tokens", "output_tokens")}
    out["stop_reason"] = res.get("subtype")
    if res.get("is_error"):
        return {**out, "error": str(res.get("result", "cli error"))[:300]}
    data = res.get("structured_output")
    if data is None:
        try:
            data = json.loads(res.get("result", ""))
        except (TypeError, json.JSONDecodeError):
            return {**out, "error": "no structured output"}
    out.update(data)
    return out


# ----------------------------------------------------------------------------------------------
# Applying corrections
# ----------------------------------------------------------------------------------------------

def _valid_value(feature, value):
    v = value.strip()
    if v.startswith("like:"):
        return v[5:] in CROPS
    if feature == "shape":
        return v in SHAPES
    if feature == "orientation":
        return v.lstrip("-").isdigit() and int(v) % 45 == 0
    if feature == "shading":
        return v.isdigit() and int(v) in FILLS
    if feature == "number":
        return v.isdigit() and 1 <= int(v) <= 6
    return False                      # size must be like:<crop>


def to_rows(name, result):
    """(applied rows, skipped rows) as override dicts."""
    applied, skipped = [], []
    for c in result.get("corrections", []):
        feature = FEATURE_NAME.get(c["feature"], c["feature"])
        row = {"name": name, "crop": c["crop"], "feature": feature, "value": str(c["value"]).strip(),
               "note": f"{c['confidence']}: {c['reason']}"[:300]}
        ok = c["confidence"] in APPLY_CONFIDENCE and _valid_value(feature, row["value"])
        (applied if ok else skipped).append(row)
    return applied, skipped


def _append_overrides(rows):
    new = not LLM_OVERRIDES.exists()
    with open(LLM_OVERRIDES, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "crop", "feature", "value", "note"])
        if new:
            w.writeheader()
        w.writerows(rows)


def _passes(name, use_llm=True, overrides=None):
    kw = {"use_llm": use_llm} if overrides is None else {"overrides": overrides}
    f = lambda name, cells, options: describe_item_fixed(name, cells, options, **kw)  # noqa: E731
    c, _ = validate_extractor(extract_item=f, same=SAME, progression=PROGRESSION, names=[name], verbose=False)
    return bool(c.passed.all()) if len(c) else None


# ----------------------------------------------------------------------------------------------
# Item sets, the loop, and the report
# ----------------------------------------------------------------------------------------------

def item_set(which):
    checks_path = ROOT / "results" / "extraction_checks.csv"
    import pandas as pd
    if which == "human":
        return list(pd.read_csv(ANN / "review_log.csv")["name"])
    # use AUTOMATIC-perception validation so the set does not depend on corrections made so far
    auto = pd.read_csv(ANN / "auto_extraction_checks.csv") if (ANN / "auto_extraction_checks.csv").exists() \
        else pd.read_csv(checks_path)
    ok = auto.groupby("name").passed.all()
    if which == "failing":
        return list(ok[~ok].index)
    if which == "controls":
        return list(ok[ok].sample(20, random_state=6795).index)
    raise ValueError(which)


def _done():
    if not LOG.exists():
        return {}
    out = {}
    for line in LOG.read_text().splitlines():
        r = json.loads(line)
        if "error" in r:            # failed requests (e.g. usage limit hit) are retried on the next run
            continue
        out[(r["set"], r["name"])] = r
    return out


def run(which, effort, workers, limit, dry_run, backend="cli", model=None):
    names = item_set(which)
    if dry_run:
        content = build_content(names[0])
        print(SYSTEM, "\n\n--- user content for", names[0], "---")
        for b in content:
            print(b["text"] if b["type"] == "text" else f"[image {len(b['source']['data']) * 3 // 4 // 1024} KB]")
        return
    done = _done()
    todo = [n for n in names if (which, n) not in done][:limit]
    print(f"{which}: {len(names)} items, {len(todo)} to annotate ({len(names) - len(todo)} already done)")
    if backend == "api":
        client = _client()
        call = lambda n: annotate(client, n, effort)  # noqa: E731
    else:
        call = lambda n: annotate_cli(n, model)  # noqa: E731
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(call, n): n for n in todo}
        for k, fut in enumerate(cf.as_completed(futures), 1):
            name = futures[fut]
            result = fut.result()
            applied, skipped = to_rows(name, result)
            if which == "failing" and applied and "error" not in result:
                _append_overrides(applied)
            rec = {"set": which, "name": name, "backend": backend,
                   "model": MODEL if backend == "api" else (model or "cli default"),
                   "effort": effort if backend == "api" else None, **result,
                   "applied": applied if which == "failing" else [], "proposed": applied, "skipped": skipped}
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  [{k}/{len(todo)}] {name}: {len(applied)} corrections"
                  + (f", {len(skipped)} skipped" if skipped else "") + (f"  ERROR {result['error']}" if "error" in result else ""))


def report():
    import pandas as pd
    done = _done()
    if not done:
        print("no LLM annotations yet"); return
    recs = pd.DataFrame(done.values())
    tok_in = sum(r.get("usage", {}).get("input_tokens", 0) for r in done.values())
    tok_out = sum(r.get("usage", {}).get("output_tokens", 0) for r in done.values())
    print(f"requests: {len(recs)}   errors: {recs['error'].notna().sum() if 'error' in recs else 0}   "
          f"tokens in/out: {tok_in:,} / {tok_out:,}")

    # 1. agreement with Victor on the items he reviewed (compare LLM proposals with his corrections)
    human = load_overrides(OVERRIDES)
    hs = recs[recs["set"] == "human"]
    if len(hs):
        agree = total_h = total_l = 0
        for r in hs.itertuples():                     # compare WHICH values were corrected (crop, feature)
            h = {(c, f) for c, f, _ in human.get(r.name, [])}
            l = {(p["crop"], p["feature"]) for p in r.proposed}
            agree += len(h & l); total_h += len(h); total_l += len(l)
        print(f"\nagreement with Victor ({len(hs)} items): {agree} values corrected by both; "
              f"Victor corrected {total_h} values, the LLM {total_l}")
        for r in hs.itertuples():
            ov = {r.name: [(p["crop"], p["feature"], p["value"]) for p in r.proposed]}
            print(f"  {r.name}: passes with Victor's fixes = {_passes(r.name, use_llm=False)}, "
                  f"with LLM's fixes alone = {_passes(r.name, overrides=ov)}")

    # 2. controls: items whose perception already passes; how often does the LLM "correct" them?
    cs = recs[recs["set"] == "controls"]
    if len(cs):
        n_corr = cs["proposed"].map(len)
        broke = sum(not _passes(r.name, overrides={r.name: [(p["crop"], p["feature"], p["value"]) for p in r.proposed]})
                    for r in cs.itertuples())
        print(f"\ncontrols ({len(cs)} passing items): {int((n_corr > 0).sum())} got at least one correction "
              f"({int(n_corr.sum())} total); {broke} would then FAIL validation (false corrections)")

    # 3. failing items: how many pass after LLM (+ human) corrections
    fs = recs[recs["set"] == "failing"]
    if len(fs):
        now = [_passes(n) for n in fs["name"]]
        print(f"\nfailing items annotated: {len(fs)}; now passing every check: {sum(now)} "
              f"({sum(now) / len(fs):.1%}); corrections applied: {int(fs['applied'].map(len).sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["failing", "human", "controls"])
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--backend", choices=["cli", "api"], default="cli")
    ap.add_argument("--model", default=None, help="cli backend: model alias, e.g. sonnet or opus (default: CLI default)")
    ap.add_argument("--limit", type=int, default=10_000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    ANN.mkdir(exist_ok=True)
    if a.report:
        report()
    elif a.set:
        run(a.set, a.effort, a.workers, a.limit, a.dry_run, a.backend, a.model)
    else:
        ap.print_help()
