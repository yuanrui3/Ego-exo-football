"""Exercise the eight local comparison views at two widths in headless Chrome."""
from pathlib import Path
import os
import re
import subprocess
import tempfile

CHROME = Path(os.environ["ProgramFiles"])/"Google/Chrome/Application/chrome.exe"
PAGE = Path(__file__).with_name("compare.html")
CHECK = """
try {
const visible = () => [...document.querySelectorAll("section")].filter(el=>el.offsetWidth);
if(visible().length!=1 || visible()[0].id!=="replay_soft_vs_frozen")throw Error("default");
let n = 0;
for(const g of document.querySelectorAll('input[name=games]')){
  for(const m of document.querySelectorAll('input[name=model]')){
    g.labels[0].click();
    m.labels[0].click();
    const views = visible();
    if(views.length!==1 || views[0].id!==g.id+"_"+m.id)throw Error("wrong view");
    if(views[0].querySelectorAll(".track i").length!==6)throw Error("bars");
    if(document.documentElement.scrollWidth>document.documentElement.clientWidth+1)throw Error("overflow");
    n++;
  }
}
document.body.dataset.verified = n;
} catch (e) {document.body.dataset.reason=e.message}
"""


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        path = root/"view.html"
        path.write_text(PAGE.read_text(encoding="utf8").replace("</html>", "<script>"+CHECK+"</script></html>"),
                        encoding="utf8")
        for width in (390,1280):
            run = subprocess.run([str(CHROME), "--headless", "--disable-gpu", "--no-first-run",
                "--disable-extensions","--disable-background-networking","--disable-sync",
                "--virtual-time-budget=2000",
                f"--window-size={width},900",f"--user-data-dir={root/'profile'}","--dump-dom",path.as_uri()],
                capture_output=True,timeout=55)
            if run.returncode or not re.search(rb'data-verified="8"',run.stdout):
                raise RuntimeError(f"View test failed at {width}, exit {run.returncode}, "
                                   f"{run.stderr[-500:]} {run.stdout[:180]} {re.findall(rb'<body[^>]*>',run.stdout)[:1]}")
            print(width, "all eight comparison panels verified")


if __name__ == "__main__":
    main()
