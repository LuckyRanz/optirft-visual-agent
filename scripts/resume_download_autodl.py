"""Single-Password Resumable Binary SSH Downloader for AutoDL Multimodal GGUFs & Adapters.

Downloads all 3 Project-2 model artifacts directly to `E:\\OptiRFT_Models\\` over ONE single
SSH connection (only paste AutoDL password ONCE!), resuming from exact byte offsets if
disconnected and verifying `GGUF` magic headers automatically:
  1. `mmproj-optirft-qwen2.5-vl-3b-f16.gguf` (~1.3 GiB FP16 ViT Vision Projector)
  2. `optirft-qwen2.5-vl-3b-q4_k_m.gguf`      (~1.8 GiB Q4_K_M 3B Language Backbone)
  3. `optirft-3b-adapters.tar.gz`             (~989 MiB All 3 Trained LoRA Adapters)

Usage in Windows PowerShell (after switching AutoDL to ¥0.1/hr 无卡模式开机):
    python "C:\\Users\\wuqian\\.gemini\\antigravity\\scratch\\vlm-optical-agent\\scripts\\resume_download_autodl.py" --port <PORT> --host root@<HOST>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

DEFAULT_REMOTE_FILES = [
    "/root/autodl-tmp/optirft-gguf/mmproj-optirft-qwen2.5-vl-3b-f16.gguf",
    "/root/autodl-tmp/optirft-gguf/optirft-qwen2.5-vl-3b-q4_k_m.gguf",
    "/root/autodl-tmp/optirft-3b-adapters.tar.gz",
]


def _read_exact_to_file(stdout, f, needed: int, offset: int, total: int, label: str) -> int:
    got = 0
    t0 = time.monotonic()
    while got < needed:
        to_read = min(1024 * 1024, needed - got)
        chunk = stdout.read(to_read)
        if not chunk:
            break
        f.write(chunk)
        got += len(chunk)
        cur = offset + got
        elapsed = max(time.monotonic() - t0, 0.001)
        speed = (got / (1024**2)) / elapsed
        pct = cur * 100.0 / total
        rem = int((total - cur) / max(got / elapsed, 1.0))
        print(
            f"\r[{label}] {pct:6.2f}% | {cur / (1024**2):7.1f} / {total / (1024**2):7.1f} MiB | "
            f"{speed:5.2f} MiB/s | ETA {rem // 60:02d}:{rem % 60:02d}   ",
            end="",
            flush=True,
        )
    print()
    return got


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int, help="AutoDL SSH port (check latest port after 无卡模式开机)")
    parser.add_argument("--host", required=True, help="e.g. root@connect.westb.seetacloud.com (or just connect...)")
    parser.add_argument("--out", type=Path, default=Path(r"E:\OptiRFT_Models"))
    parser.add_argument("--files", nargs="*", default=DEFAULT_REMOTE_FILES)
    args = parser.parse_args()

    host = args.host if "@" in args.host else f"root@{args.host}"
    args.out.mkdir(parents=True, exist_ok=True)

    plan = []
    remote_parts = []
    for rp in args.files:
        lp = args.out / Path(rp).name
        off = lp.stat().st_size if lp.is_file() else 0
        plan.append((rp, lp, off))
        remote_parts.append(
            f"sz=$(stat -c %s '{rp}') && echo \"$sz\" && "
            f"if [ \"$sz\" -gt {off} ]; then tail -c +{off + 1} '{rp}'; fi"
        )

    print(f"目标保存目录: {args.out}（全程不占 C 盘空间）")
    for _, lp, off in plan:
        print(f"  - {lp.name}: 本地已有 {off / (1024**2):.1f} MiB")
    print("\n请在下方出现 password: 提示时右键粘贴一次 AutoDL 密码并回车（3 个文件复用同一连接自动续传）...")

    cmd = [
        "ssh",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=6",
        "-p",
        str(args.port),
        host,
        " && ".join(remote_parts),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None

    all_ok = True
    for rp, lp, off in plan:
        hdr = proc.stdout.readline()
        if not hdr:
            all_ok = False
            print(f"\n[中断] 连接在读取 {lp.name} 时断开，按 ↑ 重新运行本命令即可无缝断点续传！")
            break
        total = int(hdr.decode("ascii").strip())
        if off >= total and total > 0:
            print(f"[已完成] {lp.name} ({total / (1024**2):.1f} MiB)")
            continue
        needed = total - off
        mode = "ab" if off > 0 else "wb"
        with lp.open(mode) as f:
            got = _read_exact_to_file(proc.stdout, f, needed, off, total, lp.name)
        if off + got != total:
            all_ok = False
            print(f"[未完待续] {lp.name} 已下载 {(off + got) * 100.0 / total:.2f}%，按 ↑ 重新运行本命令即可继续！")
            break
        if lp.suffix == ".gguf":
            magic = lp.open("rb").read(4)
            assert magic == b"GGUF", f"GGUF 文件头异常: {magic!r}"
            print(f"[校验通过] {lp} ({total:,} bytes, header={magic!r})")
        else:
            print(f"[校验通过] {lp} ({total:,} bytes)")

    proc.wait()
    if all_ok:
        print("\n=== 全部 3 个模型权重文件已 100% 下载并校验保存在 E:\\OptiRFT_Models ！现在可以彻底关闭释放 AutoDL 实例了！ ===")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
