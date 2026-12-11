# 真机策略 π_real 训练指南（Stage 5，D_real + D'_synth co-train）

把自己采的真实遥操作 demo（D_real）和重新渲染的合成数据（D'_synth）各自处理成 zarr，再一起训练一个看两张相机图像的策略 π_real，最后部署到 FR3。本文按本机的数据和硬件（RTX 4090 24 GB、内存 61 GB、处理数据前磁盘剩约 130 GiB，2026-11-30）写出每一步的命令。

| 名称 | 内容 | 位置（`data/raw/diffik/...`） |
|---|---|---|
| **D_real** | 45 条 FR3 遥操作 demo，完整 one_leg 任务，全分辨率图像，共约 68 GiB（单个 1–2.7 GB），平均约 870 帧/条 | `real/one_leg/teleop/med/success/*.pkl` |
| **D'_synth** | 488 条 ResiP rollout，用 Isaac Sim 按 FR3 重新渲染并做了域随机化，240×320，共 145 GB | `sim/one_leg_render_fr3/rollout/med/ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth/success/*.pkl` |

D'_synth 平均约 690–720 帧/条。它的来历和渲染参数见同目录的 `README.txt`，渲染流程见 [3_EXPERT_ROLLOUT_SYNTH_GUIDE.md](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md)。

---

## 1. 流程一览

| 步骤 | 做什么 | 产出 |
|---|---|---|
| 0 | 确认旋转裁剪已经是逐步裁剪 | — |
| 1 | 处理 D_real，单线程，分 2 批 | `processed/diffik/real/one_leg/teleop/med/success/part_{0,1}.zarr` |
| 2 | 处理 D'_synth，每批 25 条，共 20 批 | `processed/diffik/sim/one_leg_render_fr3/rollout/med/success/part_{0..19}.zarr` |
| 3 | 训练前检查 | — |
| 4 | co-train π_real，再训一个只用真实数据的对照组 | `outputs/<date>/<time>/models/<run>/actor_chkpt_*.pt` |
| 5 | 上传 checkpoint 到 WandB，在 FR3 上部署 | 真机评估记录 |

所有命令都在仓库根目录、`resip` 环境里运行。训练请在自己的终端里跑，不要放到后台无人看管。

---

## 2. 通用设置

本机没有全局设置数据目录的环境变量，每个新终端先执行：

```bash
cd /home/kaiyuan.luo/ResiP
conda activate resip
export DATA_DIR_RAW=$PWD/data DATA_DIR_PROCESSED=$PWD/data
```

代码会在这两个目录后面再拼上 `raw/` 和 `processed/`。

### 处理数据时的内存

`process_pickles` 会把一整批数据都放在内存里，最后才写盘。本机除这个脚本外通常已经占用约 19 GB。Ubuntu 的 `systemd-oomd` 在用户会话内存压力超过 50% 并持续 20 秒时，会把整个终端标签页连同里面的进程一起关掉，看起来像终端"闪退"。实测峰值（2026-11-30，`/usr/bin/time -v` 的 `Maximum resident set size`）：

| 数据 | 设置 | 峰值内存 |
|---|---|---|
| D'_synth | 25 条，`--n-cpus 4` | 18 GB（每条约 0.7 GB，所以 50 条约 36 GB，会被杀） |
| D_real | 2 条 / 6 条，`--n-cpus 4` | 19.8 / 30.2 GB（每个线程加载一个全分辨率 pickle 要约 8–10 GB） |
| D_real | 23 条 / 22 条，`--n-cpus 1`（实际处理用的设置） | 34.8 / 31.4 GB |

所以 synth 每批 25 条，real 用单线程。real 每批 23 条已经接近上限（加上已占的 19 GB 约 54 GB），以后再处理 real 建议每批约 15 条。处理时另开一个终端运行 `watch -n 2 free -g`，available 降到 10 GB 以下就按 Ctrl+C，把每批改小。

`--chunk-size 1` 还需要 2026-11-30 对 `process_pickles.py` 写入循环的修复：在此之前，非图像数组（整个数组只有一个块）会按行写入，每写一行都要重写整个数组。chunk-size 为 1 时页缓存被迅速写满，也会触发 `systemd-oomd`。

---

## 3. 第 0 步：旋转裁剪必须是逐步的

`process_pickles.py` 会裁剪每一步的动作：位置每轴 ±2.5 cm，旋转 0.35 rad（约 20°）。旧版 `clip_quat_xyzw_magnitude` 对整条 episode 的旋转一起算一个范数，超过就把每一步按同一个比例缩小。结果是 `action/pos` 的旋转目标只剩原来的约 1/10，策略学出来几乎不转。

这个问题已在 2026-11-30 改为逐步裁剪（[utils.py:103](../src/data_processing/utils.py#L103)）。确认一下：

```bash
grep -n "axis=-1, keepdims=True" src/data_processing/utils.py   # 有输出说明是新版
```

- real 和 synth 必须都用新版处理，两边的动作标签尺度才一致。
- 修复前处理的 zarr（包括作者发布的）仍然是旧的缩放，不要和新 zarr 混在一起训练。
- 背景见 [DATA_GUIDE.md](DATA_GUIDE.md) §11 第 4 条和 [3_EXPERT_ROLLOUT_SYNTH_GUIDE.md](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md) §4.1。

---

## 4. 第 1 步：处理 D_real

真实 pickle 是全分辨率的，每个线程加载一个就要约 8–10 GB 内存，所以用单线程，分两批（23 + 22 条）：

```bash
for k in 0 1; do
  /usr/bin/time -v python -m src.data_processing.process_pickles \
    -c diffik -d real -f one_leg -s teleop -r med -o success \
    --offset $((k*23)) --max-files 23 --output-suffix part_$k \
    --chunk-size 1 --n-cpus 1 2>&1 | tee scratch/process_real_part_$k.log
done
```

- **读取**：`data/raw/diffik/real/one_leg/teleop/med/success/*.pkl`，按文件名排序，两批不重叠。同目录里的 `.mp4` 不会被读。
- **写入**：`data/processed/diffik/real/one_leg/teleop/med/success/part_{0,1}.zarr`。
- **图像**：腕部相机直接缩放到 240×320，前视相机先缩放再裁剪。和 D'_synth 渲染时的处理方式一样。
- **`--chunk-size 1`**：每帧单独压缩成一块。训练时要从磁盘读图（第 4 步），默认的 1000 帧一块会让每取一个样本都要解压约 230 MB。
- **内存和耗时**：实测每批峰值 31–35 GB，每批 2–2.5 分钟（2026-11-30）。余量不大，以后建议每批约 15 条（`--max-files 15`，`k` 取 0 1 2，`--offset $((k*15))`）。
- **大小**：处理后约 15 GiB（实测每张图压缩后 174–224 KB，几乎压不动，推测是真实相机的噪声所致）。
- **先筛掉失败的 demo**：遥操作脚本把每条保存的 demo 都标成成功，失败的要在处理前手动删掉。

---

## 5. 第 2 步：处理 D'_synth

### 5.1 先跑一批，看大小

```bash
/usr/bin/time -v python -m src.data_processing.process_pickles \
  -c diffik -d sim -f one_leg_render_fr3 -s rollout -r med -o success \
  --suffix ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth \
  --offset 0 --max-files 25 --output-suffix part_0 \
  --chunk-size 1 --n-cpus 4 2>&1 | tee scratch/process_synth_part_0.log
```

- **读取**：排序后的前 25 个 pickle。
- **写入**：`data/processed/diffik/sim/one_leg_render_fr3/rollout/med/success/part_0.zarr`。
- 图像已经是 240×320，直接存，不再缩放裁剪。

跑完检查：

```bash
P=data/processed/diffik/sim/one_leg_render_fr3/rollout/med/success
du -sh $P/part_0.zarr
grep "Maximum resident" scratch/process_synth_part_0.log
python scripts/visualize_data.py info $P/part_0.zarr
```

2026-11-30 的实测结果：

| 项目 | part_0 |
|---|---|
| 耗时 / 峰值内存 | 28 秒 / 18 GB |
| 条数 / 帧数 | 25 条，18042 帧（每条 559–1000 帧，平均 722） |
| 大小 | 4.1 GiB |
| 旋转领先量（第 6 节脚本） | 平均 0.083 rad，p95 0.177，最大 0.302 |
| 夹爪动作 | 只有 ±1 |

- **磁盘**：按 part_0 推算，synth 全部约 76–80 GiB，real 约 15 GiB，合计约 91–95 GiB（单位与 `du -sh`、`df -h` 一致，都是 GiB）。处理 part_0 后磁盘剩约 118 GiB，全部处理完约剩 23–27 GiB。处理期间不要同时往盘里写其他大文件；不够时可以先清理 `wandb_cache/`、`outputs/` 等目录。145 GB 的 raw 渲染 pickle 要等 zarr 全部验证无误后再决定是否删除，删了就只能重新渲染。
- **压缩率**：synth 每张图压缩到约 118 KB，约为原始的一半；real 每张图 174–224 KB，几乎压不动。

### 5.2 剩下 19 批

```bash
for k in $(seq 1 19); do
  /usr/bin/time -v python -m src.data_processing.process_pickles \
    -c diffik -d sim -f one_leg_render_fr3 -s rollout -r med -o success \
    --suffix ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth \
    --offset $((k*25)) --max-files 25 --output-suffix part_$k \
    --chunk-size 1 --n-cpus 4 2>&1 | tee scratch/process_synth_part_$k.log
done
```

每批约 30 秒。最后一批（`part_19`）是 13 条。某一批中断后要重跑，加 `--overwrite`。

---

## 6. 第 3 步：训练前检查

| 检查 | 方法 | 通过标准 |
|---|---|---|
| zarr 内容 | 对每个 part 跑 `visualize_data.py info` | `color_image1/2` 形状为 (N, 240, 320, 3)；episode 数加起来：real 45，synth 488 |
| 裁剪修复生效 | 下面的脚本 | rollout 数据的旋转领先量平均在 0.1 rad 量级，不是 0.01 |
| 图像和相机顺序 | 下面的 `video` 命令，real 和 synth 各看几条 | 左边腕部、右边前视；画面构图、夹爪位置、颜色和真实场景接近；夹爪指令和画面里夹住零件的时刻对得上 |
| 动作覆盖范围 | `notebooks/07_real_vs_sim_state_action_space.ipynb` | sim 的 action xyz 覆盖 real 的 |

看视频。每个 part 的 zarr 都叫 `part_k`，视频输出到 `<out-dir>/part_k/`，所以 real 和 synth 要用不同的 `--out-dir`，否则同名的 part 会互相覆盖。默认 30 fps，是实际速度的 3 倍；加 `--fps 10` 按实际速度播放。

```bash
R=data/processed/diffik/real/one_leg/teleop/med/success
S=data/processed/diffik/sim/one_leg_render_fr3/rollout/med/success
python scripts/visualize_data.py video $R/part_0.zarr  --episodes 0 5  --out-dir viz/check_real
python scripts/visualize_data.py video $R/part_1.zarr  --episodes 0 10 --out-dir viz/check_real
python scripts/visualize_data.py video $S/part_0.zarr  --episodes 0 5  --out-dir viz/check_synth
python scripts/visualize_data.py video $S/part_10.zarr --episodes 0 5  --out-dir viz/check_synth
python scripts/visualize_data.py video $S/part_19.zarr --episodes 0 5  --out-dir viz/check_synth
```

`visualize_data.py` 读 real 和 synth 的 zarr 需要 2026-11-30 的修复：这些 zarr 的 `parts_poses` 是空数组，块大小被写成 0，zarr 读它时会报 `ZeroDivisionError`。

旋转领先量检查（`action/pos` 的目标姿态和当前 `robot_state` 姿态之间的夹角）：

```bash
python - data/processed/diffik/sim/one_leg_render_fr3/rollout/med/success/part_0.zarr <<'EOF'
import sys, zarr, numpy as np
from src.common.geometry import np_rot_6d_to_matrix
z = zarr.open(sys.argv[1], "r")
rs, ap = z["robot_state"][:], z["action/pos"][:]
rel = np.einsum("nji,njk->nik", np_rot_6d_to_matrix(rs[:, 3:9]), np_rot_6d_to_matrix(ap[:, 3:9]))
ang = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1))
print(f"{len(z['episode_ends'])} episodes, rotation lead: mean {ang.mean():.4f} rad, p95 {np.percentile(ang, 95):.4f} rad, max {ang.max():.4f} rad")
EOF
```

作为对照，修复前处理的 `sim/one_leg/teleop/med/success.zarr` 输出的平均值是 0.0096 rad，最大值 0.0297 rad。

### 2026-11-30 的检查结果

| | D'_synth | D_real |
|---|---|---|
| zarr / 条数 / 帧数 | 20 个 / 488 条 / 335138 帧 | 2 个 / 45 条 / 39328 帧 |
| 和 raw pickle 对照 | 一一对应，没有缺失、重复或多余 | 同左 |
| 每条长度（最短/中位/最长） | 549 / 668 / 1000 | 590 / 908 / 1124 |
| 结构、NaN、全黑或全白帧 | 没有问题 | 没有问题 |
| 旋转领先量（平均 / 最大） | 0.085 / 0.333 rad | 0.105 / 0.328 rad |
| 位置裁剪触发比例 | 0.7% 的步 | 3.9% 的步 |
| 插入起点标记 | — | 34/45 条有 |
| 图像像素平均值中位数（腕部 / 前视） | 163 / 113 | 90 / 51 |
| 大小 | 77 GiB | 17 GiB |

- **动作覆盖范围**：92% 的 real 动作 xyz 落在 synth 每个轴的 0.5%–99.5% 分位范围内。超出的点几乎都在每条 episode 的前 40%（移动和抓取阶段）：real 的 x 更靠近基座（3.8% 的步），y 两侧各超出约 2%。后 60%（插入和拧螺丝）基本都在范围内。
- **⚠️ real 画面明显更暗**：real 的桌面接近黑色；synth 的桌面在绿、棕、深灰之间变化，零件有时是粉色或淡紫色。见第 9 节。

---

## 7. 第 4 步：co-train π_real

### 7.1 前提：两处训练代码的修复（2026-11-30）

- **从磁盘读图时读错帧**（[src/dataset/zarr.py](../src/dataset/zarr.py)）：`load_into_memory=false` 时，每帧在 zarr 里的序号原来用 `uint8` 存，每 256 帧就绕回 0。每个 zarr 只会用到前 256 帧的图像，而且和动作、状态对不上。训练不报错，loss 照常下降，但策略学不到看图做动作。现在改成了 `int64`，在 22 个 zarr 上随机抽 300 个样本验证过：图像和状态都对应正确的帧。
- **数据加载器**（[src/dataset/dataloader.py](../src/dataset/dataloader.py)、[src/train/bc.py](../src/train/bc.py)）：训练集的 worker 现在常驻。原来每个 epoch（100 步）都重启 20 个 worker，第一个 batch 要等约 2.3 秒，现在约 0.04 秒。另外去掉了 `itertools.cycle` 对整个 epoch 所有 batch 的缓存：读 100 个 batch 时，可用内存的下降从 23.8 GB 降到 13.5 GB。

确认代码是新版：

```bash
grep -n "np.int64" src/dataset/zarr.py                      # 应有 zarr_idx 和 within_zarr_idx 两行
grep -n "persistent_workers=cfg" src/train/bc.py            # 应有一行
```

### 7.2 设置

```bash
cd /home/kaiyuan.luo/ResiP && conda activate resip
export DATA_DIR_RAW=$PWD/data DATA_DIR_PROCESSED=$PWD/data
R=diffik/real/one_leg/teleop/med/success
S=diffik/sim/one_leg_render_fr3/rollout/med/success
PATHS="$R/part_0.zarr,$R/part_1.zarr$(for k in $(seq 0 19); do printf ",$S/part_$k.zarr"; done)"
```

`task=one_leg` 必须写上：`base.yaml` 要求必须给 `task`，而 `real_ol_cotrain.yaml` 只有旧键名 `furniture`，漏掉的话训练循环一开始就会报 `Missing mandatory value: task`。数据已经由 `data_paths_override` 指定，`task` 在这里只用作标签。

WandB entity 用以前训练时用的 `kaiyuan-luo-agile-agile-robots`。co-train 和对照组放在同一个 project `one_leg-real-cotrain` 里，方便对比。

### 7.3 冒烟测试（几分钟）

```bash
python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer task=one_leg \
  "data.data_paths_override=[$PATHS]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true \
  wandb.entity=kaiyuan-luo-agile-agile-robots wandb.project=one_leg-real-cotrain \
  dryrun=true
```

`dryrun=true` 会关掉 WandB，每个 zarr 只读前 5 条，每个 epoch 只跑 10 步，并且不用 worker。看两件事：

- `Using data from …` 列出 22 个 zarr（这里只读了部分数据，所以 episode 数不是 533）。
- 2026-11-30 实测：模型共 31.52M 参数（两个图像编码器各 11.18M，diffusion 主干 9.04M）。第一次运行会从 Google Drive 下载 R3M 权重（330 MB，存到 `~/.r3m/r3m_18/`），以后不用再下。
- 显存够不够：另开一个终端运行 `nvidia-smi`。如果出现 CUDA OOM，正式训练时改成 `training.batch_size=128`。

### 7.4 正式 co-train

用 BF16 混合精度（`training.mixed_precision=true`，见 7.6）：

```bash
python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer task=one_leg \
  "data.data_paths_override=[$PATHS]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true training.mixed_precision=true \
  wandb.entity=kaiyuan-luo-agile-agile-robots wandb.project=one_leg-real-cotrain \
  wandb.name=cotrain-real45-synth488-bf16 \
  dryrun=false
```

要按论文的 FP32 训练，就去掉 `training.mixed_precision=true`，并换一个 `wandb.name`。

- **模型**：两个 ResNet18 图像编码器（R3M 预训练权重）加 transformer diffusion 主干。观测是 `robot_state` 和两张图，不用零件位姿。输出绝对末端位姿（`control_mode: pos`）。
- **`data.data_paths_override`**：必须用它列出所有 zarr，路径相对于 `$DATA_DIR_PROCESSED/processed`。按 task/environment 自动查找只认 `success.zarr`，找不到 `part_k.zarr`，还会把 state-only 的 `sim/one_leg` 数据混进来。
- **`data.load_into_memory=false`**：默认会把全部图像读进内存，约 100 GB，超过 61 GB。关掉后只把非图像数据放进内存，图像每个样本从 zarr 读一帧（所以处理时要用 `--chunk-size 1`）。
- **学习率预热和梯度裁剪**：两个 warmup 和论文 Table X 一致。`clip_grad_norm` 来自作者最终的训练脚本。
- **batch 256** 放不下 24 GB 时改成 `training.batch_size=128`，但就和论文设置不一样了。
- **启动后确认**：`Using data from …` 列出 22 个 zarr，`Loading dataset of N episodes` 中 N = 533，并打印 `Mixed precision (BF16 autocast): on`。
- **WandB 保持在线**：部署脚本只从 WandB 加载权重。
- **每次训练用不同的 `wandb.name`**：名字重复不会覆盖任何文件（每次训练有自己的 Hydra 输出目录和 WandB run ID），但 WandB 上会分不清。而且用 `wandb.continue_run_id` 续训时，[bc.py](../src/train/bc.py) 会按名字在 `outputs/*/*/models/<名字>/` 里找修改时间最新的 `actor_chkpt_last.pt`，重名时可能加载到另一次训练的 checkpoint。
- **时长**：5000 个 epoch × 100 步，共 50 万步。实测 FP32 约 53 小时，BF16 约 38 小时（7.6）。中途在 WandB 上看 test loss 曲线，判断要不要提前停。

### 7.5 只用真实数据的对照组

```bash
python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer task=one_leg \
  "data.data_paths_override=[$R/part_0.zarr,$R/part_1.zarr]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true training.mixed_precision=true \
  wandb.entity=kaiyuan-luo-agile-agile-robots wandb.project=one_leg-real-cotrain \
  wandb.name=realonly-real45-bf16 \
  dryrun=false
```

启动时 N 应为 45。对照组要和 co-train 用同样的精度，否则两者的差别里会混进精度的影响。两个正式训练都要占满整块 4090，只能一个跑完再跑另一个。最后看 Real+Sim 在真机上是否比 Real-only 成功率高；论文里 40 条 real demo 时分别是 5–6/10 和 2–3/10。

### 7.6 在 4090 上的性能

以下是 2026-11-30 的实测结果（FP32 是正式训练跑了约 40 个 epoch 后的数字）。

| 方面 | 情况 |
|---|---|
| FP32 速度 | 每步约 380 ms（2.63 步/秒），每个 epoch 约 38.5 秒，5000 个 epoch 约 53 小时。瓶颈在 GPU |
| FP32 显存和利用率 | 训练进程 18.0 GB（加上远程桌面共 18.6 / 24.5 GB）；GPU 利用率 100%，功耗约 240 / 450 W |
| BF16 速度 | 每步约 274 ms（3.65 步/秒），比 FP32 快 1.39 倍，50 万步约 38 小时 |
| 数据加载 | 20 个 worker、batch 256，稳定在约 45 ms 一个 batch（约 5700 个样本/秒）。每个样本要从两个 zarr 各解压一帧 |
| worker 启动 | 只有第一个 epoch 要等约 2.9 秒，之后每个 epoch 的第一个 batch 约 0.04 秒 |
| 内存 | 读数据部分让可用内存下降约 13.5 GB，主要是 20 个 worker 和预取的 batch。加上机器上已占的约 19 GB，离 `systemd-oomd` 的界限还有余量 |

每步慢的主要原因：每步要把 512 张 224×224 图像（256 个样本 × 2 个相机）过两个 ResNet18 的前向和反向，还要在 GPU 上做颜色抖动、高斯模糊和裁剪。作为对比，状态 BC 每步约 180 ms（[1_BC_TRAINING_GUIDE.md](1_BC_TRAINING_GUIDE.md)）。这是估计，没有逐项测过。

论文没有写训练用了多久。作者的 co-train 脚本申请的时间上限是 36 小时（Cannon 集群，GPU 型号没写）或 48 小时（Supercloud，V100），见 `slurm/bc/cannon/real_ol_demo_scaling/7_ol_cotrain.sh` 和 `slurm/bc/supercloud/real_ol_cotrain_v2/`。

#### BF16 混合精度

`training.mixed_precision=true` 会让 [bc.py](../src/train/bc.py) 在训练、评估和采样的前向计算外面包一层 `torch.autocast(dtype=torch.bfloat16)`：

- 卷积和矩阵乘法用 BF16 计算，乘积在 FP32 里累加。loss、LayerNorm、softmax 等对精度敏感的运算由 autocast 自动保持 FP32。
- 反向传播、梯度裁剪、优化器状态和权重都是 FP32，checkpoint 和部署时的推理也不受影响。
- BF16 的数值范围和 FP32 一样，不需要 GradScaler。
- 如果 GPU 不支持 BF16，会直接报错退出。V100 等 Volta 架构的显卡不支持；RTX 30/40 系列和 A100 支持。
- 默认关闭。这个配置项是作者留在 `training.yaml` 里的，但原来的代码从没读过它。

验证（2026-11-30，一个 32 样本的真实 batch，权重、增强和噪声都相同，关掉 dropout）：

| 对比 | loss | 梯度方向（余弦相似度） | 梯度大小 |
|---|---|---|---|
| FP32 和 FP32 重跑 | 完全相同 | 1.0000 | 相同 |
| FP32 和 BF16 | 相差 0.007% | 1.0000 | 4.213 对 4.212 |

开着 dropout 时梯度余弦相似度只有约 0.79，那是因为两次运行抽到的 dropout 屏蔽不同，和 BF16 无关。

BF16 会改变数值，也偏离了论文设置，最终要看真机成功率。可以拿 FP32 run 在 WandB 上的早期曲线对照：同一 epoch 下 `epoch_loss`、`test_epoch_loss` 和 `action_sample/val_action_mse_error_pos`、`_rot` 应该在同一水平。

BF16 的提速（1.39 倍）低于 BF16 算力翻倍带来的上限，因为图像增强、数据搬运到 GPU、优化器更新等部分不会变快。BF16 下每步约 274 ms，仍远慢于数据加载的约 45 ms，所以瓶颈仍在 GPU。只要 GPU 每步慢于约 45 ms，数据加载就不是瓶颈。如果以后 GPU 快到接近这个数，可以试着增加 `data.dataloader_workers`（本机 32 核）。训练时运行 `nvidia-smi dmon -s u` 看 GPU 利用率：长期低于约 80% 就说明在等数据。

### 7.7 checkpoint

图像训练不在 sim 里评估，所以没有 `best_success_rate`。本地 `outputs/<date>/<time>/models/<run>/` 下会有：

- `actor_chkpt_best_test_loss.pt`
- `actor_chkpt_last.pt`
- 每 250 个 epoch 一个 `actor_chkpt_<epoch>.pt`

这些都不会自动上传到 WandB。

---

## 8. 第 5 步：部署到 FR3

原来的 `src/real/minimal.py` 不能直接用在 FR3 上（2026-12-02 检查）：

- 它要同时用 Polymetis/`rdt`（只在 `polymetis-local` 环境里，torch 1.13，只有 CPU）和策略代码（只在 `resip` 环境里，torch 2.3 + CUDA）。
- Polymetis 服务器地址写死成原作者的 IP，`DiffIKWrapper` 的调用方式也和装好的 lars-dev 版本不符。
- 只能从 WandB 下载模型。
- 夹爪张开到 0.08 m，而遥操作时是 0.065 m。checkpoint 里夹爪宽度的范围是 0–0.0652 m，0.08 m 超出了训练范围。
- 相机用自动曝光，D_real 录制时用的是 `src/real/camera_settings.py` 里的固定值。

所以改成两个进程，`minimal.py` 保持不变：

| 脚本 | 环境 | 作用 |
|---|---|---|
| [src/real/policy_server.py](../src/real/policy_server.py) | `resip` | 从本地 checkpoint 加载策略（checkpoint 自带训练配置，不需要 WandB），在 GPU 上推理，通过本机 zmq 每步返回一个动作。试验之间不用重新加载 |
| [src/real/minimal_fr3.py](../src/real/minimal_fr3.py) | `polymetis-local` | 回到初始位姿、读相机和机器人状态、执行动作。上面几处不一致都按 `teleop_sm_fr3.py` 改过，改动列表在文件开头 |

图像处理（腕部整张缩放，前视先裁中间 4:3 再缩放）和 14 维机器人状态（夹爪尖端位置、四元数、末端线速度和角速度、夹爪宽度）都和 `minimal.py` 一样，策略内部再转成 16 维。

**离线检查（2026-12-02，epoch 4999）**：把一条 D_real 示范的观测逐步发给 `policy_server`，开环比较预测结果和示范：

| | 腕部、前视顺序正确 | 腕部、前视对调（对照） |
|---|---|---|
| 预测目标位置和 1 步后实际位置的距离（中位数） | 0.85 cm | 1.37 cm |
| 夹爪指令方向和示范一致的步数 | 97% | 72% |

每个动作块推理约 30 ms（第一次约 0.4 s），一次往返约 7 ms。第一次在笔记本上启动 `policy_server` 时会下载 R3M 权重（约 330 MB），已经下载过。

### 8.1 每次部署

一共五个终端。前两个是 Polymetis 的机械臂服务器和夹爪服务器，和遥操作时一样（[4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md) §5.2，这里是不用实时内核的 Path B）。`minimal_fr3.py` 两个都要连，缺一个就会在启动时报错。

```bash
# 终端 1：Polymetis 机械臂服务器（polymetis-local）
conda activate polymetis-local
launch_robot.py robot_client=franka_hardware robot_client.executable_cfg.robot_ip=172.16.0.2 use_real_time=false

# 终端 2：Polymetis 夹爪服务器（polymetis-local）
conda activate polymetis-local
launch_gripper.py gripper=franka_hand gripper.executable_cfg.robot_ip=172.16.0.2

# 终端 3：策略（resip），在 ~/ResiP 下，一直开着
conda activate resip
python -m src.real.policy_server \
  --wt-path outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16/actor_chkpt_4999.pt

# 终端 4：meshcat（polymetis-local）
conda activate polymetis-local
meshcat-server

# 终端 5：机械臂客户端（polymetis-local），在 ~/ResiP 下，每次运行是一次试验
conda activate polymetis-local
python -m src.real.minimal_fr3 --save_dir data/eval/real/one_leg/4999
```

停止 Polymetis 服务器时在各自终端按 Ctrl+C。如果再次启动时报 `Port unavailable`，说明旧的服务器还在运行，先执行 `pkill -9 run_server`。

1. **空跑**（不加 `-ex`）：仍会先回到初始位姿（`--start insert_screw` 时还会合上夹爪、移到起点，§8.3），之后机械臂和夹爪都不再接收指令，夹爪切换只打印出来。在 meshcat 里看目标位姿是否合理。结束时会打印每步周期和推理时间。
2. **真跑**：加 `-ex`。手里拿着急停（enabling device）。
3. 按键：`t` 成功、`n` 失败（都会结束这次试验并保存记录），`p` 暂停/继续，Ctrl-C 中止（记为 `aborted`）。每次试验在 `<save_dir>` 下保存两个同名文件：
   - `<时间>_<结果>.pkl`：每步的机器人状态（14 维）、7 个关节角和关节速度（`joint_pos`、`joint_vel`，rad 和 rad/s，和机器人状态同时读取）、动作（10 维，策略的原始输出）、时间戳、是否开始了新动作块、推理耗时（`infer_ms` 是这一步请求的耗时，`chunk_ms` 是这一步开始的动作块的推理耗时），以及夹爪切换、暂停和转角被限制（`rot_clamped`，步数和原始转角）的步数，`--start insert_screw` 时还有起点（`start`），不含图像。试验结束时还会打印每个关节离 Polymetis 位置限位最近的距离，以及峰值速度占速度上限的比例，接近 1 的就是差点触发保护的关节。
   - `<时间>_<结果>.mp4`：两台相机的视频，左边腕部、右边前视，各 640×480，就是每步发给策略的那两帧。前视画面上的黄框是策略实际看到的 224×224 区域，底部状态栏显示时间、步数、夹爪宽度、夹爪开合和新动作块。夹爪等待和手动暂停期间也会每 100 ms 录一帧（橙色和红色状态栏），所以按 10 fps 播放就是真实速度。H.264 编码，约每分钟 4 MB，VS Code 和浏览器都能直接播放。编码在后台线程里进行，不影响 10 Hz 的节奏；试验结束时要多等几秒完成编码。
   - 真跑时如果 Polymetis 停掉了阻抗控制器（例如触发了关节速度上限），试验会立即结束，记为 `robot_error`，不再继续发指令。之后重新运行终端 5 即可，它会重新启动阻抗控制器。
   - Polymetis 从安全停机到换掉控制器要约 1.5 s，这期间机械臂已经不动了，目标检查（`--max_target_jump`、`--max_target_rot`）可能先触发暂停。这时如果有关节速度接近上限，会提示"可能是 Polymetis 安全停机"。试验结束时如果控制器已经停了，会打印 WARNING，并在 pkl 里记 `controller_stopped = True`；结果仍按你按的键记录（例如 2026-12-10T16:18:58 记成了 success，但最后一圈没拧完就停了）。
4. 下一次试验：摆好零件，重新运行终端 5 的命令，其他终端不用动。它会重新回到初始位姿（关节角带 ±5° 随机），并清空策略的观测队列和 warm start。

常用选项：

| 选项 | 默认 | 作用 |
|---|---|---|
| `--no_precise_wait` | 关 | 默认像遥操作一样严格按 10 Hz 运行。加上这个选项会换回 `minimal.py` 的节奏（动作块内每步之间 `sleep(0.025)`），在这台笔记本上实测约 22–23 Hz，**不要用来真跑**，原因见下文 |
| `--max_target_jump` | 0.08 | 真跑时，目标位置离当前夹爪尖端超过这个距离（m）就自动暂停，按 `p` 继续；0 关闭 |
| `--max_target_rot` | 30 | 真跑时，目标姿态和当前姿态相差超过这个角度（°）就自动暂停；0 关闭。遥操作时每步最多转约 18° |
| `--max_step_rot` | 18 | 每步发给机器人的目标，相对当前夹爪尖朝向最多转这么多度（沿同一转轴缩小），和遥操作的每步上限一致（D_real 里最大 18.8°）。策略输出的是绝对位姿，手腕跟不上时目标会越领先越多；第 7 关节的速度约等于 5.5 × 领先角（rad），领先超过约 26° 就会超过 2.51 rad/s 的速度上限（2026-12-10T16:18:58，松开桌腿后往回转，领先 28°）。今天其他 16 次真跑里只有 3 步会被限制。0 关闭 |
| `--max_steps` | 0（不限） | 超过这么多步自动记为失败 |
| `--no_video` | 关 | 不录相机视频 |
| `--no_gripper_pause` | 关 | 默认和 `minimal.py` 一样，夹爪每次开合后整个循环停 1.5 s：不调用策略、不发新目标，机械臂保持最后的目标。加上这个选项后循环照常运行，和录 D_real（遥操作在开合后继续记录 15 步）以及仿真数据一致，策略能看到夹爪合拢的过程。原作者真机上用的是带暂停的版本，这个选项还没有在真机上比较过 |
| `--server_ip` | localhost | Polymetis 服务器地址 |
| `--start` | full | `full`：从初始位姿、夹爪张开开始（one_leg）。`insert_screw`：先手动把桌腿放进夹爪，再移到示范的插入起点（one_leg_insert_screw，见 §8.3）。checkpoint 的 task 和这个选项对不上时会打印 WARNING |
| `--start_pos_noise` / `--start_rot_noise` | 0.02 / 5 | `--start insert_screw`：在固定起点上加的位置噪声（m，每个轴均匀分布）和转角噪声（°，随机转轴，最大这么多） |
| `--start_move_s` | 4 | `--start insert_screw`：从初始位姿移到起点用的时间（s） |
| `--seed` | 随机 | 初始位姿噪声和起点抽样的随机种子 |
| `policy_server --inference-steps / --action-horizon` | 8 / 8 | 和 `minimal.py` 相同；仿真实验没找到更好的设置（[5b](5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md) §6.1） |
| `policy_server --blend-steps N` | 0（关） | 动作块交界处交叉过渡：新动作块的前 N 步和上一个动作块对这几步的计划按 1/(N+1)、…、N/(N+1) 逐步过渡，夹爪指令只用新动作块的。用来减小交界处目标的跳变（[5b](5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md) §7.1）。真机上推荐用 `--blend-steps 3`（§7.2） |
| `policy_server --temporal-ensemble` | 关 | 时间集成（ACT 的做法）：每步都推理，执行最近 `--te-horizon`（默认 8）个动作块对当前这一步的动作的加权平均，权重 exp(−`--te-decay`·i)，i = 0 是最旧的（默认 0.01，接近平均）。夹爪也取平均。每步推理约 35 ms，10 Hz 来得及。和 `--blend-steps` 二选一。**真机上抓桌腿时会转过头，不推荐**（[5b](5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md) §7.2） |
| `policy_server --prefetch` | 关 | 提前一步推理：每个动作块执行到最后一步时，先把这一步的动作回给 `minimal_fr3`，再用这一步的观测预测下一个动作块（从它的第 2 个动作开始执行，第 1 个对应刚执行完的这一步）。推理在机械臂执行这一步的 100 ms 里完成，新动作块的第一步不再晚约 30 ms，消除 130/70 ms 一长一短的节奏；代价是新动作块用的观测早 100 ms。可以和 `--blend-steps` 一起用。夹爪等待或暂停之后，`minimal_fr3` 会让服务器丢掉提前算好的动作块，下一步重新推理 |

建议先测 epoch 4999，它在仿真里最好（16%）。`best_test_loss` 在仿真里只有 6%。

**为什么必须严格 10 Hz（2026-12-02 的真跑）**：最初的版本沿用 `minimal.py` 的节奏，那里的 `precise_wait` 被注释掉了，只在动作块内每步之间 `sleep(0.025)`。在这台笔记本上每步实际约 44 ms（sleep 25 ms + 向策略要动作约 6 ms + 读相机、查机器人状态、发目标约 12 ms；推理步约 50 ms），也就是约 **22–23 Hz**。策略的动作序列是按 10 Hz 学的，于是所有动作都快了约 2.3 倍。五次真跑里有四次在夹爪松开后、手腕转回去时越转越快，目标转角比当前领先 70° 以上。15:10 那次有服务器日志：第 7 关节转速超过了 Polymetis 配置的 2.51 rad/s 上限，服务器停掉了控制器。现在默认严格 10 Hz，推理步约 50 ms，仍在 100 ms 的周期以内。`--max_target_rot 30` 在这四次里都会在失控前暂停；正常夹取时目标转角差最多约 26°，不会被误拦。

### 8.2 评估

从固定的一组初始零件位姿跑 10 次，分阶段记录是否成功（corner / grasp / insert / screw），和论文 Table II 一致。重点看两件事：桌板有没有推到位（策略要等桌板到位才去夹桌腿），以及松手前桌腿有没有对准孔（[5b](5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md) §4）。

夹爪切换逻辑沿用 `minimal.py`：动作最后一维变号、绝对值超过 0.019，并且距上次切换超过 20 步时才切换，之后等 1.5 s（`--no_gripper_pause` 时不等）。更多部署细节见 [4_REAL_ROBOT_FR3_GUIDE.md](4_REAL_ROBOT_FR3_GUIDE.md) §7。

### 8.3 one_leg_insert_screw 策略（`--start insert_screw`）

这种策略只学了"手里拿着桌腿、从孔上方开始插入并拧紧"这一段。训练用的真机数据，是从完整示范里切出来的，起点是录制时按键标记的插入起点（[DATA_GUIDE.md](DATA_GUIDE.md) 的 segment 部分）。所以每次试验开始前，桌腿要已经在手里，机械臂要在孔的斜上方。

```bash
# 终端 3
python -m src.real.policy_server \
  --wt-path outputs/2026-12-09/15-58-21.976803/models/cotrain-olis-real45-synth447-bf16/actor_chkpt_3749.pt \
  --blend-steps 3 --prefetch
# 终端 5
python -m src.real.minimal_fr3 --save_dir data/eval/real/one_leg_insert_screw/3749 --start insert_screw -ex
```

每次试验的流程：

1. 摆好场景：桌板推到 fixture 角落，其他三条腿放在平时的位置，要插的那条腿拿在手里。
2. 机械臂回到初始位姿，夹爪张开。终端提示后，把桌腿放进两指之间：桌腿竖直向下、螺纹端朝下，手指夹在顶端的方块上（印着编号的那一面对着腕部相机）。扶住桌腿按 Enter，夹爪合上（速度和力与策略抓取时相同）。
3. 检查夹爪宽度：合上后每 0.1 s 读一次宽度，等它稳定（连续 0.3 s 变化不到 0.5 mm，最多等 3 s）再判断。Polymetis 的 `grasp(blocking=True)` 只等服务器收下命令，不等手指停下，所以不能马上读。示范里拿着桌腿时是 2.8–2.9 cm，不在 2.3–3.6 cm 之间就打印读到的宽度变化，重新张开，再放一次。
4. 机械臂移到起点：固定起点 `INSERT_SCREW_START`（`minimal_fr3.py` 里的常量）加上随机噪声，和 home 位姿加随机噪声的做法一样。位置每个轴加 ±`--start_pos_noise`（默认 2 cm，均匀分布）；姿态绕一个随机方向的轴再转 0–`--start_rot_noise`（默认 5°，均匀分布），所以倾斜和绕竖直轴的朝向都会变。用 Polymetis 的 `move_to_ee_pose` 在 `--start_move_s` 秒内沿直线平滑移过去。终端会打印目标位姿和到达后的误差，移动后夹爪宽度不对会提示桌腿可能滑了。
5. 策略开始运行，夹爪状态从"合上"开始，所以第一次切换只能是策略松手。

空跑时第 2–4 步也照样执行（夹爪会合上、机械臂会移到起点），这样策略看到的就是它真正的起始画面，之后才不再发指令。pkl 里的 `start` 记录了目标和实际到达的夹爪尖位姿（`target_tip`、`reached_tip`，4×4）、两者的误差，以及合上后和移动后的夹爪宽度（`held_width`、`width_after_move`）。

固定起点取自示范：46 条 D_real 示范里有 34 条带插入标记，取它们在标记那一步的夹爪尖位置中位数 (59.0, 14.2, 18.2) cm 和平均朝向（偏离竖直向下约 15°）。这 34 个起点本身分布在 x 52–65、y 10–19、z 11.5–22 cm，朝向离平均朝向中位数 10°、最多 20°，所以默认的 ±2 cm、5° 噪声仍在示范范围内，要覆盖更大的范围可以调大。插入时松手的高度约 8 cm，起点比它高约 10 cm。这些是录示范时机器人坐标系下的绝对位置，前提是 fixture 没有移动过。

调用 `move_to_ee_pose` 时位姿要转成 `float32`：Polymetis 的 IK 是 TorchScript 写的，收到 `float64` 张量不会报错，但解出来的关节角是错的（同一个起点误差 754 mm，转成 `float32` 后 0.01 mm）。

---

## 9. 已知风险

- **桌面颜色和光照随机范围偏大**：D'_synth 的随机范围比真实场景大，只有约 5% 的帧颜色接近真实桌面。实测 real 画面也明显更暗（像素平均值的中位数：前视 51 对 113，腕部 90 对 163，见第 6 节）。如果 Real+Sim 不比 Real-only 好，优先考虑缩小随机范围，或改成每条 episode 随机一次，然后重新渲染。输出放到新的 `one_leg_render_*` 文件夹，不要覆盖现有数据。
- **real 和 synth 的条数比例**：45 比 488，和论文的约 40 比 400 接近。训练配置里有 `data.minority_class_power` 可以给真实数据过采样，默认关闭，目前没有试过。
- **相机增强写死在代码里**：图像增强参数写在 `src/common/vision.py`，和论文 Table XI–XII 略有不同，不能通过命令行覆盖（[0_IMPLEMENTATION_GUIDE.md](0_IMPLEMENTATION_GUIDE.md) Stage 5）。
- **小 zarr 加载失败**：episode 少于 4 条的 real zarr 会加载失败（[DATA_GUIDE.md](DATA_GUIDE.md) §11 第 9 条）。按上面的分批方式不会遇到。
