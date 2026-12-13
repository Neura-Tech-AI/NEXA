"""Exercise checkpoint upload/restore commands with a local fake rclone remote."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_stream import restore_drive_file, sync_drive_file


def main():
    with tempfile.TemporaryDirectory(prefix="neuron-drive-smoke-") as temp:
        root = Path(temp)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        fake_rclone = bin_dir / "rclone"
        fake_rclone.write_text(
            "#!/usr/bin/env python3\n"
            "import os, shutil, sys\n"
            "from pathlib import Path\n"
            "assert sys.argv[1] == 'copyto'\n"
            "src, dst = sys.argv[2], sys.argv[3]\n"
            "base = Path(os.environ['FAKE_RCLONE_ROOT'])\n"
            "def resolve(value):\n"
            "    if value.startswith('gdrive:'):\n"
            "        return base / value[len('gdrive:'):].lstrip('/')\n"
            "    return Path(value)\n"
            "source, target = resolve(src), resolve(dst)\n"
            "if not source.is_file(): sys.exit(3)\n"
            "target.parent.mkdir(parents=True, exist_ok=True)\n"
            "shutil.copy2(source, target)\n",
            encoding="utf-8",
        )
        fake_rclone.chmod(0o755)
        env_path = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        os.environ["PATH"] = env_path
        os.environ["FAKE_RCLONE_ROOT"] = str(root / "remote")
        args = SimpleNamespace(drive_remote="gdrive:run-001")

        local_checkpoint = root / "latest.pt"
        local_checkpoint.write_bytes(b"fake checkpoint bytes")
        sync_drive_file(local_checkpoint, args)
        remote_checkpoint = root / "remote" / "run-001" / "latest.pt"
        assert remote_checkpoint.read_bytes() == b"fake checkpoint bytes"

        restored = root / "restored.pt"
        assert restore_drive_file("latest.pt", restored, args, required=True)
        assert restored.read_bytes() == local_checkpoint.read_bytes()

    print("Neuron Drive-sync smoke test passed: upload, overwrite target path, and restore via rclone wrapper.")


if __name__ == "__main__":
    main()
