# 项目三 onRunPod Runbook

## Summary

- 目标：在 RunPod 双卡 GPU pod 上完成项目三 GPU 部分，严格满足手册 4.2(f) 和 4.3 DoD。
- 前置条件：本地已完成 `项目三pre-RunPod.md`，CPU 版 `prepare / train / eval + pytest` 全绿，并且项目三分支已 push 到 GitHub。
- 纪律：代码、数据、训练产物一律通过 git 进出 pod；不要网页拖文件；不要依赖 pod 持久存储；用完立刻关 pod，总费用控制在 `$5` 以内。

## RunPod Setup

- 租一台双卡 GPU pod：优先 community cloud 的 `2x RTX 4090` 或 `2x A4000`，使用 PyTorch/CUDA 镜像。
- 连接 pod 后先确认 GPU：

```bash
nvidia-smi
python - <<'PY'
import torch
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
PY
```

- Clone 项目三分支：

```bash
git clone -b p3-gnn https://github.com/HerryW0108/mle-warmup.git
cd mle-warmup
```

- 安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install pandas pyarrow networkx pytest scikit-learn matplotlib
pip install torch torch_geometric
```

## GPU Execution

- 先在 pod 上快速复验本地红线产物：

```bash
python -m pytest
python -m p3_gnn prepare --n-graphs 300 --output data/gnn/
```

- 双卡并行独立实验，两个 seed 同时跑：

```bash
mkdir -p runs/gnn_gpu

CUDA_VISIBLE_DEVICES=0 python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 0 --device auto \
  --output runs/gnn_gpu/seed0 \
  > runs/gnn_gpu/seed0.stdout.json 2> runs/gnn_gpu/seed0.stderr.log &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 1 --device auto \
  --output runs/gnn_gpu/seed1 \
  > runs/gnn_gpu/seed1.stdout.json 2> runs/gnn_gpu/seed1.stderr.log &
PID1=$!

nvidia-smi
wait $PID0
wait $PID1
```

- 在两个 seed 正在训练时截图 `nvidia-smi`，证明两张卡同时工作。
- DDP 单实验多卡：

```bash
torchrun --nproc_per_node=2 -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 2 --device cuda --ddp \
  --output runs/gnn_gpu/ddp \
  > runs/gnn_gpu/ddp.stdout.json 2> runs/gnn_gpu/ddp.stderr.log
```

- 评估并检查产物：

```bash
python -m p3_gnn eval --data data/gnn/ --model runs/gnn_gpu/seed0/model.pt --device cuda
python -m p3_gnn eval --data data/gnn/ --model runs/gnn_gpu/seed1/model.pt --device cuda
python -m p3_gnn summarize --runs runs/gnn_gpu/seed0 runs/gnn_gpu/seed1 --output runs/gnn_gpu/summary.json
find runs/gnn_gpu -maxdepth 3 -type f | sort
git status --short
```

## Git Recovery And PR Evidence

- 只把项目三需要的 GPU 产物通过 git 回收：

```bash
git add -f data/gnn
git add runs/gnn_gpu
git commit -m "Add project three GPU training artifacts"
git push origin p3-gnn
```

- PR description 必须补齐：
  - 做了什么
  - 怎么实现的
  - 怎么测试的
  - 哪里不确定
- PR 中必须贴：
  - 训练曲线图：train loss + val F1 随 epoch 变化
  - GNN vs logistic regression baseline 对比表
  - 至少 2 个 seed 的 test accuracy / F1 均值
  - ≤5 行结论
  - `nvidia-smi` 双卡工作截图
  - DDP 跑通说明和指标
  - RunPod 计费截图，总费用 ≤ `$5`

## Shutdown And Final DoD

- GPU 命令和 git push 完成后，立刻在 RunPod 控制台停止/删除 pod。
- 截 RunPod 计费记录图，确认费用 ≤ `$5`。
- 回本地后：

```bash
git fetch origin
git checkout p3-gnn
git pull --ff-only origin p3-gnn
python -m pytest
```

- 最后检查手册 4.3 所有 DoD：
  - `prepare` 可复现，标签来自 EDF。
  - README 解释特征不泄漏。
  - 数据按图划分。
  - GNN 和 baseline 完成 ≥2 seeds 均值评测。
  - 训练曲线、对比表、≤5 行结论在 PR 里。
  - pytest 覆盖标签一致和模型 forward shape。
  - PR 写明本地 CPU 先跑通，之后才上 GPU。
  - 双卡并行截图、DDP 结果、训练产物 git 回收、pod 已关闭、计费截图齐全。
  - PR description 四段齐全。
- 全部满足后，再回到 `MLE_入职热身手册_5天.md` 的 4.3 checklist，把对应项标成 `[x]`。

## Assumptions

- 项目三分支名使用 `p3-gnn`。
- RunPod 上使用 PyTorch/CUDA 镜像，`torch.cuda.device_count()` 必须显示 `2`。
- 最终 CLI 与 `项目三pre-RunPod.md` 保持一致；如果本地实现后参数或输出目录调整，需要同步更新本 runbook。
