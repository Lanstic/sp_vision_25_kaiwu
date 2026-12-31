"""Stream the RoboMaster ZIP64 one video at a time, verify CRC and sample frames."""

import argparse
import json
import shutil
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from armor_paths import DATA_ROOT

URL = "https://bbs-web-static.robomaster.com/upload/39696/d6ece5ff7b074ba69a902fd5429feed8/%E6%96%B0%E8%A3%85%E7%94%B2%E6%9D%BF%E8%A7%86%E9%A2%91%E7%B4%A0%E6%9D%90-%E6%97%A0%E5%A3%B0%E9%9F%B3.zip"
SIZE = 9571920823
TAIL = SIZE - 65536


def fetch(start, end, out):
    for retry in range(5):
        try:
            with requests.get(
                URL, headers={"Range": f"bytes={start}-{end - 1}"}, stream=True, timeout=(15, 60)
            ) as res:
                res.raise_for_status()
                if res.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{SIZE}":
                    raise ValueError("Invalid byte range or changed archive")
                out.seek(start)
                for chunk in res.iter_content(1024 * 512):
                    out.write(chunk)
                if out.tell() != end:
                    raise OSError("Incomplete range")
            return
        except (OSError, requests.RequestException) as exc:
            if retry == 4:
                raise
            print(f"Retry {start}: {exc}", flush=True)
            time.sleep(2**retry)


def sample(args, index, info, end, tail):
    dest = args.out / f"{index:02d}"
    if dest.exists():
        if (dest / "meta.json").is_file():
            meta = json.loads((dest / "meta.json").read_text())
            if (
                meta["crc"] == f"{info.CRC:08x}"
                and meta["count"] == len(list(dest.glob("*.jpg"))) > 0
            ):
                return
        raise ValueError(
            f"Conflicting or incomplete clip in {dest}. Move it aside before retrying."
        )
    with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
        # Sparse file preserves absolute ZIP64 offsets without allocating the whole ZIP.
        video = Path(tmp) / "clip.mp4"
        with tempfile.TemporaryFile(dir=tmp) as sparse:
            sparse.seek(TAIL)
            sparse.write(tail)
            fetch(info.header_offset, end, sparse)
            with (
                zipfile.ZipFile(sparse) as archive,
                archive.open(info) as src,
                video.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst, 1024 * 1024)  # ZipExtFile checks CRC on EOF.
        hw = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if args.cuda else []
        scale = (
            "scale_cuda=1280:720:format=nv12,hwdownload,format=nv12"
            if args.cuda
            else "scale=1280:720"
        )
        name = info.filename
        if not info.flag_bits & 2048:
            name = name.encode("cp437").decode("gbk")
        # Publish metadata and frames together, even if --tmp is on a different filesystem.
        with tempfile.TemporaryDirectory(dir=args.out) as staging:
            frames = Path(staging) / "frames"
            frames.mkdir()
            subprocess.run(
                [
                    args.ffmpeg,
                    "-v",
                    "error",
                    "-xerror",
                    *hw,
                    "-i",
                    str(video),
                    "-vf",
                    f"fps=5,{scale}",
                    "-q:v",
                    "3",
                    str(frames / "%04d.jpg"),
                ],
                check=True,
            )
            count = len(list(frames.glob("*.jpg")))
            if not count:
                raise ValueError(f"No frames from {name}")
            meta = {
                "index": index,
                "source": name,
                "bytes": info.file_size,
                "crc": f"{info.CRC:08x}",
                "fps": 5,
                "count": count,
            }
            (frames / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            frames.rename(dest)
        print(index, name, count, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "frames")
    parser.add_argument("--tmp", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=args.tmp) as sparse:
        fetch(TAIL, SIZE, sparse)
        sparse.seek(TAIL)
        tail = sparse.read()
        with zipfile.ZipFile(sparse) as archive:
            entries = archive.infolist()
            ends = [i.header_offset for i in entries[1:]] + [archive.start_dir]
    jobs = {i: (info, ends[i]) for i, info in enumerate(entries) if info.filename.endswith(".mp4")}
    failures = []
    with ThreadPoolExecutor(args.workers) as pool:
        pending = {pool.submit(sample, args, i, *jobs[i], tail): i for i in jobs}
        for job in as_completed(pending):
            if job.exception():
                failures.append(pending[job])
                print(pending[job], job.exception(), flush=True)
    if failures:
        raise SystemExit(f"Rerun to retry missing clips: {failures}")


if __name__ == "__main__":
    main()
