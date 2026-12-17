"""Pack lightweight scripts & tests (<40 KB) into `OptiRFT-AutoDL-Upload.zip` for 1-second upload to AutoDL."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out_zip = ROOT / "OptiRFT-AutoDL-Upload.zip"
    include_globs = [
        "requirements-train.txt",
        "scripts/*.py",
        "scripts/*.sh",
        "jetson/*.sh",
        "jetson/*.py",
        "tests/*.py",
    ]
    count = 0
    with ZipFile(out_zip, "w", ZIP_DEFLATED) as zf:
        for pat in include_globs:
            for p in sorted(ROOT.glob(pat)):
                if p.is_file() and "__pycache__" not in p.parts:
                    rel = p.relative_to(ROOT).as_posix()
                    # Normalize shell scripts to LF line endings so Linux bash never complains about \r!
                    if p.suffix == ".sh":
                        lf_bytes = p.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
                        zf.writestr(f"vlm-optical-agent/{rel}", lf_bytes)
                    else:
                        zf.write(p, f"vlm-optical-agent/{rel}")
                    count += 1
    print(f"Created {out_zip} ({count} files, {out_zip.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
