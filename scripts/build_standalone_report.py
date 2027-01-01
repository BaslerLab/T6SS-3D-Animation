# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Bundle T6SS_Technical_Report.html + local docs/images/*.png into a single portable HTML file."""

import base64
import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_HTML = os.path.join(REPO_ROOT, "T6SS_Technical_Report.html")
OUT_HTML = os.path.join(REPO_ROOT, "T6SS_Technical_Report_Standalone.html")


def build_standalone():
    with open(SRC_HTML, "r", encoding="utf-8") as f:
        html = f.read()

    def repl_img(m):
        rel = m.group(1)
        abs_p = os.path.join(REPO_ROOT, rel)
        if not os.path.exists(abs_p):
            return m.group(0)
        with open(abs_p, "rb") as imgf:
            b64 = base64.b64encode(imgf.read()).decode("ascii")
        return f'src="data:image/png;base64,{b64}"'

    out = re.sub(r'src="(docs/images/[^"]+\.png)"', repl_img, html)
    # Remove poster relative file ref as well
    def repl_poster(m):
        rel = m.group(1)
        abs_p = os.path.join(REPO_ROOT, rel)
        if not os.path.exists(abs_p):
            return m.group(0)
        with open(abs_p, "rb") as imgf:
            b64 = base64.b64encode(imgf.read()).decode("ascii")
        return f'poster="data:image/png;base64,{b64}"'

    out = re.sub(r'poster="(docs/images/[^"]+\.png)"', repl_poster, out)

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(out)

    print("STANDALONE_REPORT_OK", {"path": OUT_HTML, "size_mb": round(os.path.getsize(OUT_HTML) / (1024.0 * 1024.0), 2)})


if __name__ == "__main__":
    build_standalone()
