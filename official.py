"""Fetch selected clips of the public DJI RoboMaster silent ZIP64 with CRC verification."""

import argparse
import concurrent.futures
import io
import shutil
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

import requests

URL = "https://bbs-web-static.robomaster.com/upload/39696/d6ece5ff7b074ba69a902fd5429feed8/%E6%96%B0%E8%A3%85%E7%94%B2%E6%9D%BF%E8%A7%86%E9%A2%91%E7%B4%A0%E6%9D%90-%E6%97%A0%E5%A3%B0%E9%9F%B3.zip"
SIZE = 9571920823
TAIL = SIZE - 65536


def fetch(a, b):
    for trial in range(5):
        try:
            with requests.get(
                URL,
                headers={"Range": f"bytes={a}-{b - 1}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(12, 65),
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {a}-{b - 1}/{SIZE}"
                ):
                    raise OSError("Unexpected range or archive changed")
                data = r.content
                if len(data) != b - a:
                    raise OSError("Short read")
                return data
        except (OSError, requests.RequestException) as e:
            if trial == 4:
                raise
            print("Retry", a, e, flush=True)
            time.sleep(2**trial)


class Slice(io.BytesIO):
    """Expose a tail region with offsets relative to the original archive."""

    def seek(self, x, whence=0):
        return super().seek(x - TAIL if whence == 0 else x, whence) + TAIL

    def tell(self):
        return super().tell() + TAIL


def download(dest, index, info, end, tail):
    path = dest / f"clip{index:02}.mp4"
    if path.exists():
        crc = 0
        with path.open("rb") as local:
            for part in iter(lambda: local.read(2**20), b""):
                crc = zlib.crc32(part, crc)
        if crc == info.CRC and path.stat().st_size == info.file_size:
            print("CRC OK, already present", path)
            return
        raise FileExistsError(f"Existing file differs: {path}")
    start = info.header_offset
    step = 8 * 1024 * 1024
    print(index, info.filename, flush=True)
    with (
        tempfile.TemporaryFile(dir=dest) as local,
        concurrent.futures.ThreadPoolExecutor(4) as pool,
    ):

        def copy_block(a):
            return fetch(a, min(a + step, end))

        for i, data in enumerate(pool.map(copy_block, range(start, end, step))):
            local.write(data)
            if i % 5 == 0:
                print(index, local.tell() // 10**6, "MB", flush=True)

        class File:
            # Physical file starts at this member. Only read this member via ZipExtFile.
            def seek(self, x, whence=0):
                return local.seek(x - start if whence == 0 else x, whence) + start

            def tell(self):
                return local.tell() + start

            def read(self, n):
                return local.read(n)

            def seekable(self):
                return True

        with zipfile.ZipFile(Slice(tail)) as archive:
            original = archive.fp
            try:
                archive.fp = File()
                with (
                    archive.open(info) as src,
                    path.with_suffix(".partial").open("wb") as out,
                ):
                    shutil.copyfileobj(src, out, 2**20)
            finally:
                archive.fp = original
        path.with_suffix(".partial").rename(path)
    print("CRC OK", path, f"{info.CRC:08x}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("index", type=int, nargs="*")
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    cache = args.dest / "tail"
    if not cache.exists():
        cache.write_bytes(fetch(TAIL, SIZE))
    tail = cache.read_bytes()
    with zipfile.ZipFile(Slice(tail)) as archive:
        infos = archive.infolist()
    for i, info in enumerate(infos):
        if info.filename.lower().endswith(".mp4"):
            if not args.index:
                print(i, info.filename, info.compress_size // 10**6)
            elif i in args.index:
                download(
                    args.dest,
                    i,
                    info,
                    infos[i + 1].header_offset
                    if i + 1 < len(infos)
                    else archive.start_dir,
                    tail,
                )
