# Data

Large raw corpora and token files are intentionally excluded from Git. For the recommended no-full-corpus-on-disk workflow, edit the small source manifest in `examples/` and run `train_stream.py`; Hugging Face datasets are read with `streaming=True`. See the root `README.md` for commands.

If using the older local-file path, put your own UTF-8 corpus here as `corpus.txt`. Use data you are legally allowed to train on, and keep dataset IDs, revisions, licenses, and backups in persistent storage. Checkpoints are also ignored by Git and should be backed up outside temporary Kaggle/Colab sessions.
