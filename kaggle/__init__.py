"""Remote Kaggle T4 training, evaluation, and ONNX export pipeline.

All heavy ML imports (PyTorch, transformers, datasets, matplotlib) are kept lazy
so pure-Python modules and local unit tests run in the lightweight local ``.venv``.
"""
