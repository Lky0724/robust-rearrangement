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

WandB entity 用以前训练时用的 `kaiyuan-luo-agile-agile-robots`。co-train 和对照组放在同一个 project `one_leg-real-cotrain` 里，方便对比。

### 7.3 冒烟测试（几分钟）

```bash
python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer \
  "data.data_paths_override=[$PATHS]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true \
  wandb.entity=kaiyuan-luo-agile-agile-robots wandb.project=one_leg-real-cotrain \
  dryrun=true
```

`dryrun=true` 会关掉 WandB，每个 zarr 只读前 5 条，每个 epoch 只跑 10 步，并且不用 worker。看两件事：

- `Using data from …` 列出 22 个 zarr（这里只读了部分数据，所以 episode 数不是 533）。
- 显存够不够：另开一个终端运行 `nvidia-smi`。如果出现 CUDA OOM，正式训练时改成 `training.batch_size=128`。

### 7.4 正式 co-train

```bash
python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer \
  "data.data_paths_override=[$PATHS]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true \
  wandb.entity=kaiyuan-luo-agile-agile-robots wandb.project=one_leg-real-cotrain \
  wandb.name=cotrain-real45-synth488 \
  dryrun=false
```

- **模型**：两个 ResNet18 图像编码器（R3M 预训练权重）加 transformer diffusion 主干。观测是 `robot_state` 和两张图，不用零件位姿。输出绝对末端位姿（`control_mode: pos`）。
- **`data.data_paths_override`**：必须用它列出所有 zarr，路径相对于 `$DATA_DIR_PROCESSED/processed`。按 task/environment 自动查找只认 `success.zarr`，找不到 `part_k.zarr`，还会把 state-only 的 `sim/one_leg` 数据混进来。
- **`data.load_into_memory=false`**：默认会把全部图像读进内存，约 100 GB，超过 61 GB。关掉后只把非图像数据放进内存，图像每个样本从 zarr 读一帧（所以处理时要用 `--chunk-size 1`）。
- **学习率预热和梯度裁剪**：两个 warmup 和论文 Table X 一致。`clip_grad_norm` 来自作者最终的训练脚本。
- **batch 256** 放不下 24 GB 时改成 `training.batch_size=128`，但就和论文设置不一样了。
- **启动后确认**：`Using data from …` 列出 22 个 zarr，`Loading dataset of N episodes` 中 N = 533。
- **WandB 保持在线**：部署脚本只从 WandB 加载权重。
- **时长**：5000 个 epoch × 100 步，共 50 万步。在 4090 上没有实测过，很可能要以天计。中途在 WandB 上看 test loss 曲线，判断要不要提前停。

### 7.5 只用真实数据的对照组

```bash
python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer \
  "data.data_paths_override=[$R/part_0.zarr,$R/part_1.zarr]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true \
  wandb.entity=kaiyuan-luo-agile-agile-robots wandb.project=one_leg-real-cotrain \
  wandb.name=realonly-real45 \
  dryrun=false
```

启动时 N 应为 45。两个正式训练都要占满整块 4090，只能一个跑完再跑另一个。最后看 Real+Sim 在真机上是否比 Real-only 成功率高；论文里 40 条 real demo 时分别是 5–6/10 和 2–3/10。

### 7.6 在 4090 上的性能

以下是 2026-11-30 的实测或代码检查结果。GPU 每一步要多久还没测。

| 方面 | 情况 |
|---|---|
| 数据加载 | 20 个 worker、batch 256，稳定在约 45 ms 一个 batch（约 5700 个样本/秒）。每个样本要从两个 zarr 各解压一帧 |
| worker 启动 | 只有第一个 epoch 要等约 2.9 秒，之后每个 epoch 的第一个 batch 约 0.04 秒 |
| 内存 | 读数据部分让可用内存下降约 13.5 GB，主要是 20 个 worker 和预取的 batch。加上机器上已占的约 19 GB，离 `systemd-oomd` 的界限还有余量 |
| 计算精度 | 全部 FP32，TF32 在 `bc.py` 里关掉了，没有混合精度。4090 的 BF16 算力约为 FP32 的 2 倍，打开混合精度大概能快 1.5–2 倍，但会改变数值、偏离论文设置，建议在第一个模型训出来之后再试 |
| 显存 | 两个 ResNet18 在 224×224 下处理 batch 256，估计 24 GB 够用，用冒烟测试确认 |

只要 GPU 每步慢于约 45 ms，数据加载就不是瓶颈。FP32 下估计是这种情况。如果以后打开 BF16，GPU 变快后数据加载可能会拖后腿，到时可以试着增加 `data.dataloader_workers`（本机 32 核）。训练时可以运行 `nvidia-smi dmon -s u` 看 GPU 利用率：长期低于约 80% 就说明在等数据。

### 7.7 checkpoint

图像训练不在 sim 里评估，所以没有 `best_success_rate`。本地 `outputs/<date>/<time>/models/<run>/` 下会有：

- `actor_chkpt_best_test_loss.pt`
- `actor_chkpt_last.pt`
- 每 250 个 epoch 一个 `actor_chkpt_<epoch>.pt`

这些都不会自动上传到 WandB。

---

## 8. 第 5 步：部署到 FR3

1. **手动上传选好的 checkpoint**到这次训练的 WandB run：

   ```python
   import wandb
   wandb.init(id="<run-id>", project="one_leg-real-cotrain", entity="kaiyuan-luo-agile-agile-robots", resume="must")
   wandb.save("outputs/<date>/<time>/models/<run>/actor_chkpt_best_test_loss.pt", policy="now")
   wandb.finish()
   ```

   文件名要能被 `-w` 匹配，默认 `best` 匹配 `actor_chkpt_best_test_loss.pt`。

2. **空跑**：只计算动作、在 meshcat 里显示，机械臂不动。检查时序和坐标系。

   ```bash
   python -m src.real.minimal -p 6000 --save_dir <eval-log-dir> --run-id one_leg-real-cotrain/<run-id>
   ```

3. **真跑**：加 `-ex`，机械臂会动。

   ```bash
   python -m src.real.minimal -p 6000 --save_dir <eval-log-dir> --run-id one_leg-real-cotrain/<run-id> -ex
   ```

4. **评估**：从固定的一组初始零件位姿跑 10 次，分阶段记录是否成功（corner / grasp / insert / screw），和论文 Table II 一致。

部署细节，包括夹爪切换逻辑，以及 rollout 不是严格 10 Hz 的问题，见 [4_REAL_ROBOT_FR3_GUIDE.md](4_REAL_ROBOT_FR3_GUIDE.md) §7。

---

## 9. 已知风险

- **桌面颜色和光照随机范围偏大**：D'_synth 的随机范围比真实场景大，只有约 5% 的帧颜色接近真实桌面。实测 real 画面也明显更暗（像素平均值的中位数：前视 51 对 113，腕部 90 对 163，见第 6 节）。如果 Real+Sim 不比 Real-only 好，优先考虑缩小随机范围，或改成每条 episode 随机一次，然后重新渲染。输出放到新的 `one_leg_render_*` 文件夹，不要覆盖现有数据。
- **real 和 synth 的条数比例**：45 比 488，和论文的约 40 比 400 接近。训练配置里有 `data.minority_class_power` 可以给真实数据过采样，默认关闭，目前没有试过。
- **相机增强写死在代码里**：图像增强参数写在 `src/common/vision.py`，和论文 Table XI–XII 略有不同，不能通过命令行覆盖（[IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) Stage 5）。
- **小 zarr 加载失败**：episode 少于 4 条的 real zarr 会加载失败（[DATA_GUIDE.md](DATA_GUIDE.md) §11 第 9 条）。按上面的分批方式不会遇到。
