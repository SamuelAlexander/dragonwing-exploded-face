"""The page in the board's own Firefox, fed by scripts/live.py on the same board. No monitor needed: it draws on a virtual 60 Hz screen.

    .venv/bin/python scripts/board_page.py --seconds 20 --out results/live-npu-page.json --shot logs/page.jpg [--size 1920 1080] [--closed]

Start scripts/live.py --npu --no-page first. Firefox runs outside its snap: inside, an old Mesa does not know the IQ-9075's GPU and
draws on the CPU. The way to a virtual screen is from the author's dragonwing-table-tennis (bench/bench-page.py)."""
import argparse, base64, functools, http.server, json, os, shutil, signal, subprocess, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEASURE = """<script type="module">
const wait=(ms)=>new Promise(r=>setTimeout(r,ms)), errs=[]; addEventListener('error',e=>errs.push(e.message)); addEventListener('unhandledrejection',e=>errs.push(String(e.reason)));
for(let i=0;i<150&&!(window.now&&window.rate&&rate.messages>0);i++) await wait(200);
const c=document.createElement('canvas').getContext('webgl2'), gpu=c?c.getParameter(c.RENDERER):'none', q=(v,u)=>v.length?+[...v].sort((a,b)=>a-b)[Math.floor(v.length*u)].toFixed(1):null;
if(OPEN) dispatchEvent(new KeyboardEvent('keydown',{code:'Space'})); await wait(OPEN?11000:3000);
const run=async(s)=>{ const gaps=[]; let l=performance.now(), on=true, n=0; const f=()=>{ const t=performance.now(); gaps.push(t-l); l=t; n++; if(on) requestAnimationFrame(f); }; requestAnimationFrame(f); await wait(s*1000); on=false; return {n:n/s,gaps}; };
const M=[]; const a=await run(SECONDS); M.push(rate.messages); window.measure=true; await wait(300); age.length=work.length=0; for(const k of Object.keys(work)) delete work[k]; await run(6);
let shot=null; if(SHOT) shot=await new Promise(r=>requestAnimationFrame(()=>r(document.getElementById('c').toDataURL('image/jpeg',.92))));
await fetch('/result',{method:'POST',body:JSON.stringify({gpu,size:[innerWidth,innerHeight,devicePixelRatio],view:OPEN?'open':'closed',pictures_per_s:+a.n.toFixed(1),gap_ms:{p50:q(a.gaps,.5),p95:q(a.gaps,.95)},results_per_s:M[0],
 frame_to_drawn_ms:{n:age.length,p50:q(age,.5),p95:q(age,.95)},draw_work_ms:{p50:q(work,.5),p95:q(work,.95)},clock_offset_ms:+(performance.timeOrigin+performance.now()-Date.now()).toFixed(1),steps:Object.fromEntries(Object.keys(work).filter(k=>isNaN(k)).map(k=>[k,[work[k].length,q(work[k],.5)]])),now:window.now,errs,shot})});
</script>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10), ap.add_argument("--out"), ap.add_argument("--shot"), ap.add_argument("--size", nargs=2, type=int, default=[1920, 1080]), ap.add_argument("--closed", action="store_true"), ap.add_argument("--prefs", default="{}", help="more Firefox settings, as JSON")
    a = ap.parse_args()
    got, result = threading.Event(), {}

    class Page(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            if self.path.split("?")[0] != "/web/": return super().do_GET()
            js = MEASURE.replace("SECONDS", str(a.seconds)).replace("OPEN", "false" if a.closed else "true").replace("SHOT", "true" if a.shot else "false")
            b = (ROOT / "web/index.html").read_text().replace("</body>", js + "</body>").encode()
            self.send_response(200), self.send_header("content-type", "text/html; charset=utf-8"), self.send_header("content-length", str(len(b))), self.end_headers(), self.wfile.write(b)
        def do_POST(self):
            result.update(json.loads(self.rfile.read(int(self.headers["content-length"])))), self.send_response(204), self.end_headers(), got.set()

    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Page, directory=ROOT))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    run, log = f"/run/user/{os.getuid()}", open("/tmp/exploded-page.log", "w")
    env = {**os.environ, "XDG_RUNTIME_DIR": run}
    env.pop("DISPLAY", None)
    go = lambda cmd, e: subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    home = Path.home() / "snap/firefox/common"
    home.mkdir(parents=True, exist_ok=True)
    prof = tempfile.mkdtemp(prefix="exploded-", dir=home)
    prefs = {"webgl.force-enabled": True, "browser.shell.checkDefaultBrowser": False, "datareporting.policy.dataSubmissionEnabled": False, "browser.aboutwelcome.enabled": False, "browser.preonboarding.enabled": False,
             "termsofuse.bypassNotification": True, "app.normandy.enabled": False, "webgl.enable-debug-renderer-info": True, "privacy.reduceTimerPrecision": False}
    prefs.update(json.loads(a.prefs))
    Path(prof, "user.js").write_text("".join(f"user_pref({json.dumps(k)}, {json.dumps(v)});\n" for k, v in prefs.items()))
    Path(prof, "xulstore.json").write_text(json.dumps({"chrome://browser/content/browser.xhtml": {"main-window": {"sizemode": "fullscreen", "width": str(a.size[0]), "height": str(a.size[1])}}}))
    procs = []
    try:
        procs.append(go(["dbus-run-session", "--", "gnome-shell", "--headless", "--no-x11", "--mode=user", "--wayland-display", "wayland-9", "--virtual-monitor", f"{a.size[0]}x{a.size[1]}@60"], env))
        for _ in range(40):
            if Path(run, "wayland-9").exists(): break
            time.sleep(0.25)
        time.sleep(2)
        procs.append(go(["/snap/firefox/current/usr/lib/firefox/firefox", "--no-remote", "--profile", prof, f"http://localhost:{web.server_port}/web/?live&feed=8780"], {**env, "WAYLAND_DISPLAY": "wayland-9", "MOZ_ENABLE_WAYLAND": "1", "GDK_BACKEND": "wayland"}))
        ok = got.wait(a.seconds + 60)
        shot = result.pop("shot", None)
        res = {"what": "the page in Firefox on the IQ-9075, on a virtual 60 Hz screen, live.py on the same board. frame_to_drawn: camera frame (JPEG) there until its drawing is finished on the GPU; the camera itself and the screen come on top", **(result if ok else {"failed": "no answer from the page"})}
        print(json.dumps(res), flush=True)
        if a.out and ok: Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        if shot: Path(a.shot).write_bytes(base64.b64decode(shot.split(",")[1]))
    finally:
        for p in reversed(procs):
            for s in (signal.SIGTERM, signal.SIGKILL):
                try: os.killpg(p.pid, s), p.wait(5); break
                except (ProcessLookupError, subprocess.TimeoutExpired): pass
        web.shutdown(), shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    main()
