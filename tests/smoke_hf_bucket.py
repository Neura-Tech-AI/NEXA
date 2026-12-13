"""Exercise HF Bucket upload/restore commands with a local fake `hf` CLI."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_stream import restore_hf_bucket_file, sync_hf_bucket_file


def main():
    with tempfile.TemporaryDirectory(prefix="neuron-hf-bucket-smoke-") as temp:
        root = Path(temp)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        fake_hf = bin_dir / "hf"
        fake_hf.write_text(
            "#!/usr/bin/env python3\n"
            "import os, shutil, sys\n"
            "from pathlib import Path\n"
            "assert sys.argv[1:3] == ['buckets', 'cp']\n"
            "src, dst = sys.argv[3], sys.argv[4]\n"
            "base = Path(os.environ['FAKE_HF_BUCKET_ROOT'])\n"
            "def resolve(value):\n"
            "    if value.startswith('hf://buckets/'):\n"
            "        return base / value[len('hf://buckets/'): ]\n"
            "    return Path(value)\n"
            "source, target = resolve(src), resolve(dst)\n"
            "if not source.is_file(): sys.exit(3)\n"
            "target.parent.mkdir(parents=True, exist_ok=True)\n"
            "shutil.copy2(source, target)\n",
            encoding="utf-8",
        )
        fake_hf.chmod(0o755)
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        os.environ["FAKE_HF_BUCKET_ROOT"] = str(root / "bucket")
        args = SimpleNamespace(hf_bucket="researcher/neuron-checkpoints", hf_prefix="run-001")

        local_checkpoint = root / "latest.pt"
        local_checkpoint.write_bytes(b"fake full-state checkpoint")
        sync_hf_bucket_file(local_checkpoint, args)
        remote_checkpoint = root / "bucket" / "researcher" / "neuron-checkpoints" / "run-001" / "latest.pt"
        assert remote_checkpoint.read_bytes() == b"fake full-state checkpoint"

        restored = root / "restored.pt"
        assert restore_hf_bucket_file("latest.pt", restored, args, required=True)
        assert restored.read_bytes() == local_checkpoint.read_bytes()

    print("Neuron HF Bucket smoke test passed: upload and restore CLI paths.")


if __name__ == "__main__":
    main()
