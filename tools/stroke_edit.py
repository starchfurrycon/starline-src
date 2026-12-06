"""画一笔：在底图上手绘一段连线，用来告诉我某条连接段该怎么走。

    python tools/stroke_edit.py --region fls          # 打开窗口（浏览器）
    python tools/stroke_edit.py --region fls --port 8899 --no-open

左边显示底图 + 现有路线（灰）+ 端点标记（③ 终点 / ① 起点），
按住左键拖一笔，松开即成形；滚轮缩放、右键拖动平移。
点「保存」后笔画写进 assets/strokes/<region>-<时间>.json（8192 画布坐标），
关掉页面即可。
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2                                                            # noqa: E402
import numpy as np                                                    # noqa: E402

from starline import mapdata, routefix                                 # noqa: E402

VIEW = 1600          # 参考图边长（画布 8192 → 1600）
STROKE_DIR = ROOT / "assets" / "strokes"
PAGE = """<!doctype html><meta charset=utf-8>
<title>画一笔 · __REGION__</title>
<style>
 html,body{margin:0;height:100%;background:#0b1016;color:#e6f2f7;
   font:14px/1.5 "Microsoft YaHei",system-ui}
 #bar{position:fixed;left:0;right:0;top:0;height:44px;display:flex;gap:10px;
   align-items:center;padding:0 12px;background:#0e1620;border-bottom:1px solid #1e2c38;z-index:5}
 button{background:#123 ;color:#cfeaf3;border:1px solid #24485a;border-radius:6px;
   padding:6px 12px;cursor:pointer;font:inherit}
 button:hover{border-color:#3d7f96}
 #hint{color:#8fa8b5;margin-left:auto}
 canvas{display:block;position:absolute;top:44px;left:0}
</style>
<div id=bar>
  <b>画一笔</b>
  <span style=color:#8fa8b5>从 ③ 终点拖到 ① 起点（大致就行）</span>
  <button id=undo>撤销</button><button id=clear>清空</button>
  <button id=save>保存</button>
  <span id=hint>滚轮缩放 · 右键拖动平移</span>
</div>
<canvas id=cv></canvas>
<script>
const REGION="__REGION__", VIEW=__VIEW__;
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
const img=new Image(); img.src='/ref.png?'+Date.now();
let scale=1, tx=0, ty=0, strokes=[], cur=null, pan=null;
function resize(){cv.width=innerWidth; cv.height=innerHeight-44; draw();}
addEventListener('resize',resize);
img.onload=()=>{ // 初始铺满
  const s=Math.min(cv.width/img.width, cv.height/img.height);
  scale=s; tx=(cv.width-img.width*s)/2; ty=(cv.height-img.height*s)/2; draw();};
function draw(){
  ctx.setTransform(1,0,0,1,0,0); ctx.fillStyle='#0b1016';
  ctx.fillRect(0,0,cv.width,cv.height);
  ctx.setTransform(scale,0,0,scale,tx,ty);
  if(img.complete) ctx.drawImage(img,0,0);
  ctx.lineWidth=3/scale; ctx.lineJoin='round'; ctx.lineCap='round';
  for(const s of strokes.concat(cur?[cur]:[])){
    if(s.length<2) continue;
    ctx.strokeStyle='#ff9d3c'; ctx.beginPath();
    ctx.moveTo(s[0][0],s[0][1]);
    for(let i=1;i<s.length;i++) ctx.lineTo(s[i][0],s[i][1]);
    ctx.stroke();
  }
}
function toView(e){return [(e.clientX-tx)/scale,(e.clientY-44-ty)/scale];}
cv.addEventListener('mousedown',e=>{
  if(e.button===2){pan={x:e.clientX-tx,y:e.clientY-ty};return;}
  cur=[toView(e)]; draw();
});
cv.addEventListener('mousemove',e=>{
  if(pan){tx=e.clientX-pan.x; ty=e.clientY-44-pan.y; draw(); return;}
  if(!cur) return;
  const p=toView(e), last=cur[cur.length-1];
  if(Math.hypot(p[0]-last[0],p[1]-last[1])>1.5){cur.push(p); draw();}
});
addEventListener('mouseup',e=>{
  if(e.button===2){pan=null;return;}
  if(cur&&cur.length>1){strokes.push(cur);} cur=null; draw();
});
cv.addEventListener('contextmenu',e=>e.preventDefault());
cv.addEventListener('wheel',e=>{
  e.preventDefault();
  const p=toView(e), k=e.deltaY<0?1.15:1/1.15;
  scale*=k; tx=e.clientX-p[0]*scale; ty=e.clientY-44-p[1]*scale; draw();
},{passive:false});
document.getElementById('undo').onclick=()=>{strokes.pop();draw();};
document.getElementById('clear').onclick=()=>{strokes=[];draw();};
document.getElementById('save').onclick=async()=>{
  const payload={region:REGION, view:VIEW, canvas:8192,
                 strokes:strokes.map(s=>s.map(p=>[+(p[0]*8192/img.width).toFixed(1),
                                                  +(p[1]*8192/img.height).toFixed(1)]))};
  const r=await fetch('/save',{method:'POST',body:JSON.stringify(payload)});
  document.getElementById('hint').textContent = r.ok ? '已保存 ✅ 可以把这一步告诉我了' : '保存失败';
};
resize();
</script>
"""


def build_reference(region: str) -> Path:
    STROKE_DIR.mkdir(parents=True, exist_ok=True)
    maps = mapdata.MapData()
    proj = maps.projection(region)
    gray = maps.level(region, 2).gray
    img = cv2.resize(gray, (VIEW, VIEW), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.convertScaleAbs(img, alpha=0.62, beta=16)
    loop = routefix.load(region)
    if loop is not None:
        pts = np.array([proj.to_canvas(x, y) for x, y in loop.points]) * (VIEW / 8192.0)
        cv2.polylines(img, [pts.astype(np.int32)], loop.loop, (90, 90, 90), 2, cv2.LINE_AA)
    marks = []
    for key, color in (("1", (120, 230, 140)), ("2", (230, 200, 120)), ("3", (240, 150, 220))):
        part = routefix.load(region, key)
        if part is None:
            continue
        end = np.array(proj.to_canvas(*part.points[-1])) * (VIEW / 8192.0)
        start = np.array(proj.to_canvas(*part.points[0])) * (VIEW / 8192.0)
        cv2.circle(img, tuple(start.astype(int)), 9, color, 2, cv2.LINE_AA)
        cv2.putText(img, key, tuple((start + [12, -8]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        cv2.drawMarker(img, tuple(end.astype(int)), color, cv2.MARKER_TRIANGLE_UP, 16, 2)
        marks.append((key, start, end))
    for key, start, end in marks:
        if key == "3":
            cv2.putText(img, "3 终点", tuple((end + [10, 20]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 150, 220), 2, cv2.LINE_AA)
        if key == "1":
            cv2.putText(img, "1 起点", tuple((start + [10, 26]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 230, 140), 2, cv2.LINE_AA)
    path = STROKE_DIR / ("ref_%s.png" % region)
    cv2.imwrite(str(path), img)
    return path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):                        # 静音
        pass

    def do_GET(self) -> None:                          # noqa: N802
        if self.path.startswith("/ref.png"):
            path = STROKE_DIR / ("ref_%s.png" % self.server.region)
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        body = PAGE.replace("__REGION__", self.server.region).replace("__VIEW__", str(VIEW))
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def do_POST(self) -> None:                         # noqa: N802
        if not self.path.startswith("/save"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        path = STROKE_DIR / ("%s-%s.json" % (payload.get("region", "stroke"),
                                             time.strftime("%m%d-%H%M%S")))
        path.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
        print("笔画已保存：%s（%d 笔）" % (path, len(payload.get("strokes") or [])))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="手绘一段连线")
    ap.add_argument("--region", default="fls", choices=("fls", "xysg"))
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args(argv)
    ref = build_reference(args.region)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.region = args.region
    url = "http://127.0.0.1:%d/" % args.port
    print("参考图：%s" % ref)
    print("窗口地址：%s   （Ctrl+C 结束）" % url)
    if not args.no_open:
        threading.Thread(target=lambda: (time.sleep(0.6), webbrowser.open(url)),
                         daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("结束")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
