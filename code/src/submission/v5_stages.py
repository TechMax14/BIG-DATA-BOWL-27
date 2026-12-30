"""Stage 16: byte-identical private V5 publication from the approved handoff.

No new empirical analyses. The existing Stage 12 validation is read-only here.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from html.parser import HTMLParser
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys

ASSETS = Path(__file__).parent / "v5_assets"
SUBMISSION_DIR = "submission/v5"
PUBLISH_NAME = "Built_to_Protect_V5.html"
MANIFEST = "submission_manifest_16.json"
APPROVED_HTML = "a20750d6191c2adb554c47ef611ee615e6e077a92ba90b1fe9a68c1680d42fa9"
APPROVED_SEAL = "f295eacaac22ca83f7fffcc114d3096ec2d64e85d090e3ee658491966ac139ef"
TITLE = "Built to Protect: A Big Ugly Evaluation"
FIGURES = [f"F{i:02}" for i in range(1, 8)]
WINDOW_DIR = "analysis/window_sensitivity_v3"
V3_DIR = "submission/v3"
WINDOW_MANIFEST = "window_sensitivity_manifest_12.json"
V3_MANIFEST = "submission_manifest_12.json"
WINDOW_SEAL = "c13619d176271011bff853a0d2eda05dbc7c67d75b828acf0ad6457bc09e072f"
V3_SEAL = "cb043334e1e109e16c609cb2d6e5036e35634eb001434d00bb4933bb2aecfb24"
WINDOW_FILES = ("window_cells.csv", "window_contrasts.csv", "window_coverage.csv", "window_diagnostics.csv")
V3_HTML = "ad003ac72450f2d5007209c39517d3f73932a1a23ca12ca0088440df52d07597"
STILL_FILES = [
    "F01_two_first_seconds.png", "F02_movement_pressure.png", "F03_three_drills.png",
    "F04_combine_to_nfl.png", "F05_scouting_review.png", "F06_position_demands.png",
    "F07_APP_position_protocol.png",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def redirected(path):
    # Windows directory junctions are not necessarily reported as symlinks.
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def safe_path(root, relative):
    root = Path(root)
    r = Path(relative)
    require(not r.is_absolute() and ".." not in r.parts and r.parts, f"Invalid relative path: {relative}")
    p = root / r
    require(p.resolve().is_relative_to(root.resolve()), f"Path escapes folder: {p}")
    for a in (p, *p.parents):
        require(not redirected(a), f"Redirected path: {a}")
        if a == root:
            break
    return p


def verify_file(root, relative, expected):
    p = safe_path(root, relative)
    require(p.is_file() and sha(p) == expected, f"Changed or missing frozen file: {p}")
    return p


def tree_hashes(root):
    root = Path(root)
    require(root.is_dir() and not redirected(root), f"Invalid folder: {root}")
    files = {}
    for p in sorted(root.rglob("*")):
        require(not redirected(p), f"Redirected file: {p}")
        if p.is_file():
            files[p.relative_to(root).as_posix()] = sha(p)
        elif not p.is_dir():
            raise ValueError(f"Unexpected filesystem item: {p}")
    return files


def validate_target(output_dir, folder):
    expected = Path(output_dir) / SUBMISSION_DIR
    require(Path(folder).resolve() == expected.resolve(), "Stage 16 writes only to submission/v5.")
    # Check the lexical destination before the entry point resolves or creates it.
    safe_path(output_dir, SUBMISSION_DIR)
    require(not expected.exists() or expected.is_dir(), f"Invalid V5 output path: {expected}")
    return expected


def verify_v5_inputs(root):
    verify_file(root, "v5_manifest.json", APPROVED_SEAL)
    m = read_json(root / "v5_manifest.json")
    require(m["version"] == "V5" and m["title"] == TITLE
            and m["primary_narrative_words"] == 1993 and m["figures"] == FIGURES
            and m["approved_html_sha256"] == APPROVED_HTML
            and len(m["inputs_sha256"]) == 53, "Approved V5 manifest structure changed.")
    for rel, digest in m["inputs_sha256"].items():
        verify_file(root, rel, digest)
    verify_file(root, "approved_v5.html", APPROVED_HTML)
    return m


def verify_stage12_outputs(output_dir):
    """Pin the actual approved local manifests; reject changes or extra outputs."""
    w = safe_path(output_dir, WINDOW_DIR)
    v = safe_path(output_dir, V3_DIR)
    wm = read_json(verify_file(w, WINDOW_MANIFEST, WINDOW_SEAL))
    vm = read_json(verify_file(v, V3_MANIFEST, V3_SEAL))
    require(wm["stage"] == "12A" and wm["passed"] is True
            and vm["stage"] == "12B" and vm["passed"] is True
            and wm["source"] == vm["source"] and vm["window_manifest_sha256"] == WINDOW_SEAL
            and vm["approved_html_sha256"] == V3_HTML and vm["main_figure_order"] == FIGURES
            and vm["output_sha256"]["Big_Uglies_V3_Submission_Mockup.html"] == V3_HTML
            and set(wm["output_sha256"]) == set(WINDOW_FILES),
            "Stage 12 approval or source lineage differs.")
    for folder, manifest, seal, record in ((w, WINDOW_MANIFEST, WINDOW_SEAL, wm),
                                           (v, V3_MANIFEST, V3_SEAL, vm)):
        expected = dict(record["output_sha256"], **{manifest: seal})
        require(tree_hashes(folder) == expected, f"Changed/missing/unexpected Stage 12 outputs: {folder}")
    return wm, vm


def verify_shared_evidence(m, vm):
    """V5 is editorial; all carried empirical CSVs and prior lineage are unchanged."""
    count = 0
    for rel, digest in m["inputs_sha256"].items():
        if not rel.startswith("assets/evidence/"):
            continue
        if rel == "assets/evidence/F07_render_manifest.json":
            continue  # approved revised APP rendering, not empirical evidence
        if rel == "assets/evidence/v3_asset_manifest.json":
            expected = vm["source"]["asset_manifest_sha256"]
        else:
            expected = vm["output_sha256"][rel.removeprefix("assets/")]
        require(digest == expected, f"V5 inherited evidence differs from Stage 12: {rel}")
        count += 1
    require(count == 18, "Unexpected inherited evidence inventory.")
    return count


class ArticleCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fig = None
        self.figures = []
        self.h1 = ""
        self.in_title = False
        self.embedded = {}
        self.controls = {}
        self.video_figures = []
        self.portraits = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "h1":
            self.in_title = True
        if tag == "figure":
            self.fig = a["id"]
            self.figures.append(self.fig)
        if self.fig and tag == "button":
            self.controls.setdefault(self.fig, set()).add(a.get("data-view"))
        if tag == "video":
            self.video_figures.append(self.fig)
            if self.fig == "F01":
                require("loop" in a, "F01 replay no longer loops.")
        if tag == "img" and a.get("class") == "portrait":
            self.portraits.append(self.fig)
        for key in ("src", "poster"):
            value = a.get(key, "")
            if self.fig and value.startswith("data:"):
                blob = base64.b64decode(value.split(",", 1)[1], validate=True)
                self.embedded.setdefault(self.fig, set()).add(hashlib.sha256(blob).hexdigest())

    def handle_endtag(self, tag):
        if tag == "h1":
            self.in_title = False
        if tag == "figure":
            self.fig = None

    def handle_data(self, data):
        if self.in_title:
            self.h1 += data


def check_html(path, m):
    require(sha(path) == APPROVED_HTML, "Rendered HTML differs from golden V5.")
    c = ArticleCheck()
    c.feed(path.read_text(encoding="utf-8"))
    c.close()
    require(c.h1 == TITLE and c.figures == FIGURES and c.video_figures == ["F01", "F07"]
            and c.portraits == ["F05", "F05"]
            and c.controls == {i: {"motion", "still"} for i in ("F01", "F05", "F07")},
            "Incorrect V5 title, figure order, media or alternate-view structure.")
    pairs = [(fid, "assets/figures/" + name) for fid, name in zip(FIGURES, STILL_FILES)]
    pairs += [
        ("F01", "assets/media/F01_Joe_Alt_replay.mp4"),
        ("F01", "assets/figures/F01_replay_start.png"),
        ("F07", "assets/media/F07_APP_position_demo.mp4"),
        ("F07", "assets/figures/F07_APP_position_poster.png"),
        ("F05", "portraits/Zach-Frazier-OL-WestVirginia.webp"),
        ("F05", "portraits/Cooper-Beebe-OL-KansasState.webp"),
    ]
    for fig, rel in pairs:
        require(m["inputs_sha256"][rel] in c.embedded.get(fig, set()), f"Missing/changed embedded {fig}: {rel}")


def render_twice(root, destination, repeat, m):
    # Call the exact sealed standalone assembler, not a copied HTML page.
    # -B avoids modifying the frozen source tree with bytecode caches.
    for output in (destination, repeat):
        result = subprocess.run(
            [sys.executable, "-B", str(root / "assemble_v5.py"), "--output", str(output)],
            cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        require(result.returncode == 0, f"Approved V5 assembler failed: {result.stderr or result.stdout}")
        check_html(output, m)
        require(output.read_bytes() == (root / "approved_v5.html").read_bytes(),
                "V5 differs byte-for-byte from the golden reference.")
    require(destination.read_bytes() == repeat.read_bytes(), "Non-deterministic V5 assembly.")


def build_packet(root, dest, repeat, seal, before):
    render_twice(root, dest / PUBLISH_NAME, repeat, seal)
    # Copy exact approved supporting inputs; the HTML is self-contained. These
    # files are review artifacts, not automatically cleared for public release.
    for rel, digest in seal["inputs_sha256"].items():
        if rel.startswith(("assets/", "portraits/")):
            out_rel = rel.removeprefix("assets/")
        elif rel in ("word_count_audit.json", "upstream_review_manifest.json"):
            out_rel = rel
        else:
            continue
        target = dest / out_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verify_file(root, rel, digest), target)
        require(sha(target) == digest, f"Supporting copy changed: {rel}")
    shutil.copyfile(root / "v5_manifest.json", dest / "approved_v5_manifest.json")
    require(sha(dest / "approved_v5_manifest.json") == APPROVED_SEAL, "V5 seal copy changed.")
    m = dict(stage="16", version="V5", passed=True, title=TITLE,
             source=before, approved_manifest_sha256=APPROVED_SEAL,
             approved_html_sha256=APPROVED_HTML, primary_narrative_words=1993,
             main_figure_order=FIGURES, independent_render_count=2,
             raw_tracking_scanned=False, empirical_models_refit=False,
             original_figures_modified=False, v3_preserved=True,
             stage14_incorporated=False, proposal_empirically_validated=False,
             competition_format_reviewed=False, portrait_rights_reviewed=False,
             publication_scope="private approved V5, not a Kaggle or public release",
             output_sha256=tree_hashes(dest))
    (dest / MANIFEST).write_bytes((json.dumps(m, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return m


def load_v3_helpers():
    # Import lazily: publication rendering itself needs only the stdlib.
    from src.submission import v3_stages
    return v3_stages


def publish_verified_packet(ready, folder):
    """Publish into an empty existing folder without removing or renaming it.

    Exclusive file creation protects any pre-existing output. The completion
    manifest is copied last, and every published byte is checked before PASS.
    """
    expected = tree_hashes(ready)
    require(MANIFEST in expected, "Staged V5 completion manifest missing.")
    folder.mkdir(exist_ok=True)
    require(not redirected(folder) and not any(folder.iterdir()),
            "V5 destination is not empty; preserve it and review.")
    created_files = []
    created_dirs = []
    try:
        for rel in sorted(expected, key=lambda rel: (rel == MANIFEST, rel)):
            src = safe_path(ready, rel)
            dst = safe_path(folder, rel)
            for parent in reversed(list(dst.parents)):
                if parent != folder and parent.is_relative_to(folder) and not parent.exists():
                    parent.mkdir()
                    created_dirs.append(parent)
            # Never overwrite even if another process creates a file mid-run.
            with src.open("rb") as inp, dst.open("xb") as out:
                created_files.append(dst)
                shutil.copyfileobj(inp, out)
            require(sha(dst) == expected[rel], f"Published V5 file changed: {rel}")
        require(tree_hashes(folder) == expected, "Published V5 packet differs from verified assembly.")
    except BaseException:
        # Roll back only items created by this invocation, not the root folder.
        for path in reversed(created_files):
            try:
                path.unlink()
            except OSError as exc:
                print(f"[WARN] Could not remove incomplete V5 file {path}: {exc}")
        for path in reversed(created_dirs):
            try:
                path.rmdir()
            except OSError as exc:
                print(f"[WARN] Could not remove empty V5 subfolder {path}: {exc}")
        raise


def run_submission_v5(data_dir, output_dir, folder):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    folder = validate_target(output_dir, folder)
    root = ASSETS.resolve()
    seal = verify_v5_inputs(root)
    print("[PASS] V5 seal, 53 inputs and golden HTML.")
    wm, vm = verify_stage12_outputs(output_dir)
    inherited = verify_shared_evidence(seal, vm)
    v3 = load_v3_helpers()
    before = v3.verify_baseline(data_dir, output_dir)
    require(before == wm["source"] == vm["source"], "Current scientific lineage differs from approved Stage 12.")
    # Compare replayed numerical estimates to V5's unchanged approved evidence,
    # using the exact existing Stage 12 comparison policy, with no model fitting.
    local_window = output_dir / WINDOW_DIR
    v3.compare_approved({name: v3.pd.read_csv(local_window / name) for name in WINDOW_FILES},
                        root / "assets/evidence")
    print(f"[PASS] Frozen scientific lineage, Stage 12A replay, intact V3 and {inherited} inherited evidence files.")
    source = dict(scientific=before, window_manifest_sha256=WINDOW_SEAL,
                  v3_manifest_sha256=V3_SEAL, publication_stage_sha256=sha(Path(__file__)))
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".v5-build-") as tmp:
        ready = Path(tmp) / "ready"
        ready.mkdir()
        build_packet(root, ready, Path(tmp) / "repeat.html", seal, source)
        verify_v5_inputs(root)
        v3.check_unchanged(data_dir, output_dir, before)
        verify_stage12_outputs(output_dir)
        validate_target(output_dir, folder)
        if folder.exists() and any(folder.iterdir()):
            require(tree_hashes(folder) == tree_hashes(ready),
                    "Existing V5 output differs from verified assembly; preserve it and review.")
            print("[PASS] Existing V5 publication matches fresh deterministic assembly; no overwrite.")
        else:
            publish_verified_packet(ready, folder)
    print("[PASS] Two independent renders match approved V5 byte-for-byte; title, 1,993 words, F01–F07, F01/F07 motion and F05 alternate views.")
    print("[PASS] Stage 12 and frozen scientific artifacts unchanged; no tracking scan or model refit.")
    print(f"Exports: {folder}\nPASS: Stage 16 approved V5 publication assembly.")
    return True
