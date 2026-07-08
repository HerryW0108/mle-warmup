# 项目三 Plan：训练 GNN 预测 EDF 调度超期节点

## Summary

- 前置：等项目二 PR #3 merge 后，同步 `main`，从最新 `main` 新建 `p3-gnn` feature branch；不直接 push `main`。
- 严格按手册第 4 部分实现项目三：本地 CPU 先跑通 `prepare / train / eval + pytest`，再上 RunPod 双卡 GPU。
- 使用手册指定 CLI 包名 `p3_gnn`；保留现有 `p3_benchmark/.gitkeep` 不作为入口，避免和手册 CLI 冲突。
- 训练代码支持 `--device auto|cpu|cuda`：本地验收显式用 `cpu`，RunPod 上可用 `auto/cuda`，无 CUDA 时 `auto` 回退 CPU。
- 完成后开项目三 PR，PR description 包含：做了什么 / 怎么实现的 / 怎么测试的 / 哪里不确定，并贴训练曲线、指标表、≤5 行结论和 RunPod 截图。

## Key Changes

- 新增 `p3_gnn` CLI，沿用前两个项目规范：stdout 只输出一行 JSON，训练日志走 stderr，成功 exit 0，失败非 0，支持 `--help`。
- 实现三个命令：
  - `python -m p3_gnn prepare --n-graphs 300 --output data/gnn/`
  - `python -m p3_gnn train --data data/gnn/ --epochs 50 --seed 0 --device cpu --output runs/gnn/`
  - `python -m p3_gnn eval --data data/gnn/ --model runs/gnn/model.pt --device cpu`
- `train/eval` 的 `--device` 行为：
  - `cpu`：强制 CPU，用于本地红线验收。
  - `cuda`：强制 CUDA；没有 CUDA 时非 0 失败。
  - `auto`：有 CUDA 用 CUDA，没有则回退 CPU；RunPod 单卡/并行实验默认可用。
  - DDP 时读取 `LOCAL_RANK`，每个 torchrun 进程绑定对应 GPU。
- `prepare` 复用 `p2_scheduler`：生成 300 张 40-80 节点 DAG；每张图运行 EDF；节点标签 `y=1` 当且仅当 `finish_hours > deadline_hours`。
- 节点特征只使用调度前可见信息：`duration_hours`、`deadline_hours`、入度、出度、最长前驱链深度、下游节点总数；禁止使用 EDF 的 `start_hours` / `finish_hours`。
- 数据按图划分 `train/val/test = 70/15/15`，同一张图的节点不能跨 split。
- 模型使用 2 层 GraphSAGE + 线性分类头；baseline 使用 sklearn logistic regression，二者使用完全相同节点特征。
- 训练产物写到 `runs/gnn/`：`model.pt`、metrics JSON、训练曲线 PNG、GNN vs baseline 对比表。
- 两个 seed 跑完后用 `summarize` 生成均值指标表，避免只报告单次结果。

## Test Plan

- 本地 CPU 必须先完成：
  - `python -m p3_gnn prepare --n-graphs 300 --output data/gnn/`
  - `python -m p3_gnn train --data data/gnn/ --epochs 50 --seed 0 --device cpu --output runs/gnn/seed0`
  - `python -m p3_gnn train --data data/gnn/ --epochs 50 --seed 1 --device cpu --output runs/gnn/seed1`
  - `python -m p3_gnn eval --data data/gnn/ --model runs/gnn/seed0/model.pt --device cpu`
  - `python -m p3_gnn summarize --runs runs/gnn/seed0 runs/gnn/seed1 --output runs/gnn/summary.json`
  - `.venv/bin/python -m pytest`
- pytest 至少覆盖：
  - 手工小图上，标签与 EDF `finish > deadline` 完全一致。
  - `prepare` 同 seed 可复现，且 split 是按图划分。
  - 模型 forward 输出形状为 `[num_nodes, 2]`。
  - `--device auto` 在无 CUDA 环境能回退 CPU，`--device cpu` 强制 CPU。
  - CLI `--help` 可用，成功 stdout 为单行 JSON。
- 指标要求：test 集报告 accuracy 和 F1，超期类为正类；至少 2 个 seed，报告均值，不只报单次结果。

## RunPod And PR Steps

- 只有本地 CPU 全流程和 pytest 都通过后，才租 RunPod 双卡 GPU pod。
- 在 RunPod 上通过 git 获取代码和回收产物：`git clone` private repo，安装依赖，运行训练；不要网页拖文件，不依赖 pod 持久存储。
- 双卡并行实验：
  - `CUDA_VISIBLE_DEVICES=0 python -m p3_gnn train --data data/gnn/ --epochs 50 --seed 0 --device auto --output runs/gnn/seed0`
  - `CUDA_VISIBLE_DEVICES=1 python -m p3_gnn train --data data/gnn/ --epochs 50 --seed 1 --device auto --output runs/gnn/seed1`
  - 截图 `nvidia-smi` 证明两张卡同时工作。
- DDP 演示：
  - `torchrun --nproc_per_node=2 -m p3_gnn train --data data/gnn/ --epochs 50 --seed 2 --device cuda --output runs/gnn/ddp --ddp`
  - 指标与单卡结果大致一致即可。
- 用完立刻关闭 pod；把 RunPod 计费截图放进 PR，费用控制在 `$5` 以内。
- PR 开好并确认 4.3 全部满足后，回到手册 `4.3 Definition of Done` 把对应 checklist 改成 `[x]`，并再次检查 Day 0 通用工作方式是否满足。

## Assumptions

- 手册中的 `p3_gnn` CLI 是项目三权威入口；现有 `p3_benchmark` 只是初始占位目录。
- 本地 `.venv` 已有 `torch`、`torch_geometric`、`sklearn`、`matplotlib`、`networkx`，实现时不需要先新增依赖安装步骤。
- RunPod 注册、付款、GPU pod 创建、GitHub private repo 凭据、`nvidia-smi` 截图、计费截图和关闭 pod 需要用户本人完成；我可以提供命令和检查步骤。
