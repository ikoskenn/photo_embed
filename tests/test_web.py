"""The web pages' scripts parse: one syntax error leaves a page blank (no status, no folders)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).parent.parent / "src" / "photo_embed" / "web"


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("page", sorted(p.name for p in WEB.glob("*.html")))
def test_page_scripts_parse(page, tmp_path):
    html = (WEB / page).read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
    assert scripts
    for i, js in enumerate(scripts):
        f = tmp_path / f"{page}.{i}.mjs"   # module syntax: top-level await is allowed
        f.write_text(js, encoding="utf-8")
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
