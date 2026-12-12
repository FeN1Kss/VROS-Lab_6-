# Лабораторна робота 6: розподілене навчання нейромережі за даними на CPU

# ЗК-61МП Чувіков Максим Варіант 26

## Запуск

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install numpy scikit-learn medmnist matplotlib
mkdir -p data results ckpt report/img
curl -L -o data/bloodmnist.npz "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"
.venv/Scripts/python -X utf8 run_all.py equiv timing train fail
.venv/Scripts/python -X utf8 tables.py
```

На Windows `torchrun` запускається через `launch.py` (обхід відсутнього libuv у збірці PyTorch). Файли: `common.py`, `train.py`, `bench.py`, `equiv.py`, `run_all.py`, `tables.py`, `results/`, `report/`.
