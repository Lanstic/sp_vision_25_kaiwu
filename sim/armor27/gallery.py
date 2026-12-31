"""Build a self-contained local index for rendered files. No network or server."""

import argparse
import json
from pathlib import Path

import cv2

from detector import BASE

videos = [
    ("compare_B7", "蓝 7 · 同帧对照", "clip70_adaptive"),
    ("compare_R3", "红 3 · 同帧对照", "clip49_adaptive"),
    ("stable_B7", "蓝 7 · 双窗回放", "clip70_adaptive"),
    ("B7_3m", "蓝 7 · 3 米旋转", "clip70_wide"),
    ("B7_2m", "蓝 7 · 2 米俯拍", "clip40_wide"),
    ("B7_5m", "蓝 7 · 5 米远景", "clip21_wide"),
    ("R7_5m", "红 7 · 5 米远景", "clip11_wide"),
    ("R3_3m", "红 3 · 3 米平视", "clip49_side"),
    ("red_blue", "红蓝交替仿真", "simulation_wide_vote"),
]


def build(dest):
    cards = []
    for key, title, log in videos:
        path = dest / (key + ".mp4")
        if not path.is_file():
            continue
        if key == "red_blue" and (dest / "simulation_adaptive_vote.json").is_file():
            log = "simulation_adaptive_vote"
        data = json.loads((dest / (log + ".json")).read_text(encoding="utf8"))
        cap = cv2.VideoCapture(str(path))
        n = len(data) if isinstance(data, list) else len(data["frames"])
        if not cap.isOpened() or n != int(cap.get(7)):
            raise ValueError(f"Invalid frame count {path}")
        for i in [0, n // 2, n - 1]:
            cap.set(1, i)
            ok, im = cap.read()
            if not ok or im.shape[:2] != (900, 1600):
                raise ValueError(f"Invalid video at {path} frame {i}")
        cap.release()
        print(key, n, "frames verified")
        changes = []
        if isinstance(data, list):
            text = "仅用于图像仿真。两张手工标角的真实装甲板贴图经过形变、模糊、变暗和暂时消失。"
            team = "X"
        else:
            s = data["result"]
            team = (
                data.get("expected")
                or key.removeprefix("compare_").removeprefix("stable_")
            )[0]
            text = f"共 {n} 帧，{s['frames_with_box']} 帧有输出。"
            if "seen" in s:
                text = f"共 {n} 帧，{s['seen']} 帧含预期编号，其中 {s['multi']} 帧同时输出至少两块同编号装甲板。"
            if key.startswith("compare_"):
                old = json.loads(
                    (dest / (log.replace("_adaptive", "_wide") + ".json")).read_text(
                        encoding="utf8"
                    )
                )
                changes = [
                    i
                    for i, (a, b) in enumerate(
                        zip(old["frames"], data["frames"], strict=True)
                    )
                    if len(a["detections"]) != len(b["detections"])
                ]
                r = old["result"]
                text = f"双板帧 {r['dual']} → {s['dual']}，中位耗时 {r['p50_ms']:.2f} → {s['p50_ms']:.2f} ms。共 {n} 帧，其中 {len(changes)} 帧的检测数量不同。"
        cards.append(
            {
                "key": key,
                "title": title,
                "log": log,
                "team": team,
                "text": text,
                "n": n,
                "changes": changes,
            }
        )
    if not cards:
        raise SystemExit("Render videos first")
    (dest / "index.html").write_text(
        HTML.replace("@@VIDEOS@@", json.dumps(cards, ensure_ascii=False)),
        encoding="utf8",
    )


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RM 2027 · 装甲板回放</title>
<style>
*{box-sizing:border-box}body{color:#e8f1f7;background:#0c1219;font:16px/1.6 system-ui,"Microsoft YaHei";margin:0 auto;padding:26px 3vw;max-width:1660px}
header,nav,.meta{display:flex;align-items:center;gap:18px;flex-wrap:wrap}header{justify-content:space-between;margin-bottom:18px}
h1{font-size:23px;margin:0}strong,a{color:#86efc2}h1 strong{font:700 24px monospace;margin-right:22px}
button{font:inherit;color:inherit;cursor:pointer;border:1px solid #304152;background:#15212e;border-radius:8px;padding:8px 14px}
button:hover,button[aria-pressed=true]{border-color:#79e7bf;background:#173c3a}main{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:26px}
aside{display:grid;gap:9px;align-content:start}aside button{display:flex;gap:12px;align-items:center;text-align:left;padding:8px}
img{width:86px;border-radius:4px}small,p{color:#acbbca}small{display:block}video{display:block;aspect-ratio:16/9;width:100%;background:#111c26;border-radius:10px}
.meta{margin:18px 0 8px}.meta b{font-size:21px}.meta a{margin-left:auto}p{margin:6px 0}
@media(max-width:920px){main{grid-template-columns:1fr}aside{grid-template-columns:repeat(auto-fit,minmax(230px,1fr))}}
</style><header><h1><strong>RM 2027</strong>装甲板回放</h1><nav><button data-f="all">全部</button><button data-f="B">蓝方</button><button data-f="R">红方</button><button data-f="X">混合仿真</button></nav></header>
<main><section><video playsinline controls preload="metadata"></video><div class="meta"><b id="title"></b><button id="prev">上一帧</button><button id="next">下一帧</button><button id="diff">下一处差异</button><a id="log" download>逐帧 JSON ↓</a></div><p id="desc"></p><small>真实片段来自官方无框视频。编号出现次数不能衡量每块板的召回率。视频中的耗时是本机单帧处理记录。</small></section><aside></aside></main>
<script>
const all=@@VIDEOS@@,q=x=>document.querySelector(x),v=q('video');let current;
function select(a){current=a;v.poster=a.key+'.jpg';v.src=a.key+'.mp4';q('#title').textContent=a.title;q('#log').href=a.log+'.json';q('#desc').textContent=a.text;
q('#diff').hidden=!a.changes.length;
document.querySelectorAll('aside button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===a.key))}
function load(f){let list=all.filter(a=>f==='all'||a.team===f);if(!list.length)return;
document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.f===f));q('aside').replaceChildren();
for(let a of list){let b=document.createElement('button');b.dataset.k=a.key;b.innerHTML='<img alt="" src="'+a.key+'.jpg"><span>'+a.title+'<small>'+a.n+' 帧</small></span>';b.onclick=()=>select(a);q('aside').append(b)}select(list[0])}
document.querySelectorAll('nav button').forEach(b=>{b.disabled=b.dataset.f!=='all'&&!all.some(a=>a.team===b.dataset.f);b.onclick=()=>load(b.dataset.f)});
function move(i){v.pause();if(isFinite(v.duration)){let step=v.duration/current.n;v.currentTime=Math.max(0,Math.min(v.duration-step*.5,(Math.floor(v.currentTime/step+.0001)+i+.5)*step))}}
q('#diff').onclick=()=>{if(!isFinite(v.duration))return;v.pause();const step=v.duration/current.n;
const frame=Math.floor(v.currentTime/step+.0001);const hit=current.changes.find(i=>i>frame)??current.changes[0];v.currentTime=(hit+.5)*step};
q('#prev').onclick=()=>move(-1);q('#next').onclick=()=>move(1);load('all')
</script></html>"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=BASE / "results")
    build(parser.parse_args().dest)
