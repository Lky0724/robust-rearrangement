# π_real 仿真评估与失败分析（相机对齐、松手过早）

本文记录 2026-12-01 至 12-02 对 co-train 策略 `cotrain-real45-synth488-bf16` 做的仿真检查：IsaacGym 相机为什么要对齐，对齐后的成功率，以及策略"没对准孔就松手"的原因和下一步实验。训练过程见 [5_REAL_POLICY_COTRAIN_GUIDE_ZH.md](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md)。

| 项 | 内容 |
|---|---|
| 策略 | 45 条 FR3 真机 demo + 488 条 FR3 重新渲染的 ResiP rollout，BF16，5000 epoch × 100 步，batch 256 |
| checkpoint | `outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16/actor_chkpt_<epoch>.pt`，每 250 epoch 一个（249 … 4999），另有 `best_test_loss`（epoch 4899） |
| 仿真 | IsaacGym `one_leg`，`--randomness med`，Panda 机械臂 |
| 对照数据 | 生成 D_synth 的 state rollout：`data/raw/diffik/sim/one_leg/rollout/med/ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth` |

**仿真成功率只适合在 checkpoint 之间做比较。** 仿真和训练图像之间还有光照、阴影、机械臂外观（Panda vs FR3）的差别，绝对数值不代表真机表现。

---

## 1. 结论

1. **原来的 IsaacGym 相机和训练图像对不上**，策略在仿真里卡在第一步"把桌板推进角落"：桌板总是少推 3–4 cm，之后一直在推，很少去夹桌腿。70 条 episode 没有一条成功。
2. **把相机换成和 Isaac Lab 重新渲染一致的位姿（`--camera fr3`）后**，推桌板和夹桌腿的节奏接近示范。每个 checkpoint 跑 50 条，成功率为 0–16%，最好的是 epoch 4999（16%）。
3. **现在的主要失败是"没对准孔就松手"。** 策略学到的是"夹起后约 65–80 步、降到某个高度就松手"这个节奏。松手的时间和高度都和示范一样，但水平位置差 0.6–2.6 cm（示范是 0.3 cm）。松手后它还会继续做拧紧的循环。论文的真机实验报告了同样的失败。
4. **原因**：老师能看到零件的精确位姿，学生只有图像；编码器做了全局平均池化，难以精确定位；只看当前一帧、动作块开环执行 8 步；训练数据里没有"对偏后修正"的例子。详见 §5。
5. **下一步**：先做不需要重新训练的推理设置实验（§6.1，`evaluate_model` 已加参数）。再考虑"老师加噪声生成修正数据"或 DAgger（§6.2）。

---

## 2. 相机对齐（`--camera fr3`）

### 2.1 原来的差别

训练图像（D'_synth）由 Isaac Lab 按真机相机标定渲染（[isaac_lab_rerender.py](../src/sim2real/isaac_lab_rerender.py)）。IsaacGym 用的是 FurnitureBench 原来的相机。两个仿真器的世界坐标相同：机器人底座都在 (−0.3, 0, 0.415)，AprilTag 都在 (0.0015, 0, 0.415)。所以相机位姿可以直接搬过来。

| | IsaacGym 原相机 | 训练图像（Isaac Lab） |
|---|---|---|
| 前视位置 | (0.90, 0, 0.65) | (0.787, 0, 0.809)，高 16 cm、近 11 cm |
| 前视俯角 | 10.4° | 25.8° |
| 前视视场 | 1280×720，HFOV 69.4°，裁成 4:3 后约 54.8° | 640×480，HFOV 55.9° |
| 腕部位置（手掌坐标系） | (−0.04, 0, 0.053)，倾斜 20° | (−0.05, 0.005, 0.04)，倾斜 17° |
| 腕部画面 | 1280×720 直接压成 320×240，横向被压缩 | 640×480 等比缩放 |

### 2.2 改动

- [src/gym/fr3_camera.py](../src/gym/fr3_camera.py)：用一个 mixin 重写 `set_camera()`。
  - 前视和腕部都按 640×480、D435 的视场角渲染。
  - 位姿取自重新渲染脚本。USD 相机朝 −Z 看、+Y 为上，IsaacGym 相机朝 +X 看、+Z 为上，所以要乘一个固定旋转来转换。
  - 腕部相机挂在 `k_ee_link` 上，它在手掌坐标系前方 0.1034 m 处，偏移量已经换算过。
- [src/gym/\_\_init\_\_.py](../src/gym/__init__.py)：`get_rl_env(..., camera="furniturebench" | "fr3")`，默认值保持原来的行为。
- [src/eval/evaluate_model.py](../src/eval/evaluate_model.py)：新增 `--camera {furniturebench,fr3}`。
- `furniture-bench` 子模块没有改动。

没有对齐的部分：光照和阴影（IsaacGym 的硬阴影很明显）、材质、机械臂外观、障碍物侧杆位置（Isaac Lab 0.185 m，IsaacGym 0.175 m）。

### 2.3 验证

在 IsaacGym 里摆出 `scratch/align/render_in/align.pkl` 记录的状态（关节角稳定后和记录值相差约 1°），用新相机各拍一帧，和 `scratch/align/real_*.png`（真机照片）、`render_out/align.pkl`（Isaac Lab 渲染）对比：

- **前视**：机械臂、障碍物、桌板基本重合。把各零件中心投影到画面上，4 条后排桌腿的投影点都落在对应零件上。
- **腕部**：桌腿、桌板边缘、左下角的手指位置一致。差别来自 IsaacGym 的阴影和高光；另外右下角能多看到一点另一根手指。

注意：从没有执行过 `conda activate resip` 的 shell 运行 IsaacGym 相机，会报 `cudaImportExternalMemory ... error 999` 然后段错误。环境的 activate 脚本会设置 `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`，正常在终端里 activate 后不会遇到这个问题。

---

## 3. 评估结果

### 3.1 原相机：卡在推桌板

原相机下每个 checkpoint 跑 10 条，每条 750 步。以 2999 和 3249 为例，和 60 条示范对比：

| | 示范 | π_real（原相机，20 条） |
|---|---|---|
| 桌板推完的时间 | 中位数第 70 步（90% 在第 141 步前） | 第 150–650 步 |
| 桌板 y | 29.1 ± 2.2 cm | 25–26 cm，18/20 条偏短 |
| 转角超过 10° | 0/60 | 6/20 |
| 夹起桌腿 | 60/60，中位数第 196 步 | 3/20 |

示范里，桌板没推到位时从不会去拿桌腿，所以策略一直停在推桌板这一步。偏差方向很一致（y 方向少推），符合相机位置不同带来的系统误差。

### 3.2 新相机：每个 checkpoint 10 条，1200 步

完整的逐条记录见 [viz/cotrain-real45-synth488-bf16_fr3cam/phase_check.txt](../viz/cotrain-real45-synth488-bf16_fr3cam/phase_check.txt)（文件开头有字段说明和汇总表）。视频在同一目录下的 `actor_chkpt_<epoch>/`。

| epoch | 成功 | 夹起桌腿 | 第 150 步前推完桌板 |
|---|---|---|---|
| 249 | 0 | 1 | 3 |
| 499 | 0 | 0 | 1 |
| 749 | 2 | 6 | 3 |
| 999 | 0 | 6 | 5 |
| 1249 | 0 | 8 | 7 |
| 1499 | 0 | 7 | 4 |
| 1749 | 0 | 5 | 3 |
| 1999 | 0 | 4 | 4 |
| 2249 | 1 | 4 | 8 |
| 2499 | 2 | 5 | 4 |
| 2749 | 0 | 6 | 6 |
| 2999 | 1 | 4 | 1 |
| 3249 | 1 | 4 | 5 |
| 3499 | 1 | 5 | 4 |
| 3749 | 2 | 4 | 3 |
| 3999 | 1 | 3 | 3 |
| 4249 | 2 | 6 | 4 |
| 4499 | 1 | 4 | 7 |
| 4749 | 1 | 3 | 3 |
| 4999 | 2 | 6 | 5 |
| best_test_loss | 1 | 5 | 4 |

从 749 开始，大约一半的 episode 能夹起桌腿，时间多在第 170–280 步，和示范的第 196 步接近。但夹起之后能完成的只有约六分之一。

### 3.3 新相机：每个 checkpoint 50 条（不保存数据）

记录在 `viz/cotrain-real45-synth488-bf16_fr3cam/sr50.txt`。只评估了 §3.2 中"`lift @ None` ≤ 5 或成功 ≥ 2/10"的 12 个 checkpoint：

| epoch | 成功率 |
|---|---|
| 749 | 14%（7/50） |
| 999 | 0%（0/50） |
| 1249 | 4%（2/50） |
| 1499 | 6%（3/50） |
| 1749 | 4%（2/50） |
| 2499 | 8%（4/50） |
| 2749 | 10%（5/50） |
| 3499 | 12%（6/50） |
| 3749 | 10%（5/50） |
| 4249 | 10%（5/50） |
| **4999** | **16%（8/50）** |
| best_test_loss（4899） | 6%（3/50） |

成功率在 10% 左右时，50 条的标准误差约 ±4–5 个百分点。两个 checkpoint 之间相差 10 个百分点以上才算比较可信。4999 是目前的首选，也建议真机先测它。test loss 最低的 checkpoint 并不是仿真里最好的。

---

## 4. 失败分析：没对准孔就松手

用新相机让 1249（夹起多、成功少）和 4999 各跑 20 条，记录夹起桌腿后**第一次下达张开夹爪指令**的那一刻，桌腿相对桌板的位置。插进孔口时，桌腿相对桌板约为 (±5.5, ±5.7, −5.5) cm（零件坐标系的 z 轴朝下，所以 z 越负越高）。

| | 示范（30 条） | 1249 | 4999 |
|---|---|---|---|
| 夹起到第一次松手 | 76 步 | 82 步 | 65 步 |
| 松手时离最近的孔（水平） | **0.3 cm** | **2.6 cm**（1.0–4.4） | 0.6 cm（0.1–2.2） |
| 松手时的 z | −5.5 cm | −5.5 cm（−2.4 到 −7.3） | −6.1 cm，有 5 条在 −7.1 到 −7.2 |
| 桌腿进了孔 | 30/30 | 0/12 | 4/9 |
| 夹起后松手的次数 | 3–4 | 16 | 11 |
| 成功 | — | 0/20 | 2/20 |

- **松手的时机和高度和示范一致，水平位置不一致。** 1249 平均差 2.6 cm，仍在同样的时间、同样的高度松手。
- **4999 有 5 条在 z ≈ −7.2 cm 时松手。** 这比插在孔口时高约 1.6 cm，说明桌腿尖顶在桌板表面上（水平差 0.6–1.5 cm），手被挡住了，策略仍然松手。
- **松手后继续拧**：示范在插好后会松开、重抓 3–4 次来拧紧，策略对没插进去的桌腿也重复这个循环，最多 25 次。4999 有 2 条插进去了，但在拧的过程中把桌腿碰掉了。
- 论文 §B（真机评估）："the policy fails to achieve precise alignment between the table leg and the hole before releasing"，并说这和仿真中观察到的一致。

---

## 5. 原因分析

### 5.1 老师和学生的信息不对称（根本原因）

合成数据来自 π_base + π_res。π_res 的输入里有零件的精确位姿（`parts_poses`），每一步都在修正，直到插在孔口才松手。π_real 只有两张图像和机械臂自身的状态（`robot_state`）。当图像分辨不出毫米级偏差时，行为克隆最容易学到的是和松手相关、又能精确观测到的量："夹起之后过了多久"和"末端降到多高"。§4 的表格正是这个现象：时间和高度都对，水平位置不对。

### 5.2 模型结构不擅长毫米级定位

- **全局平均池化**：R3M ResNet18 把整张图压成 512 维（`fc = Identity`，前面是 avgpool），再投影到 128 维，"桌腿尖在孔左边 5 mm"这种空间信息很难保留。原版 Diffusion Policy 用 spatial softmax 一类的结构就是为了保留位置。
- **分辨率**：前视相机离桌面约 0.8 m，240×320 图上一个像素约 2.5 mm。插入时孔还会被桌腿和夹爪挡住一部分。
- **随机平移裁剪**：前视图训练时先中心裁成 240×280，再随机裁成 224×224，水平最多偏移 ±28 像素、垂直 ±8 像素（[vision.py:28-29](../src/common/vision.py#L28-L29)）。模型因此不能依赖绝对位置，只能看相对位置。鲁棒性提高了，但精确定位更难。
- **训练分布内的误差也不够小**：验证集上 `action_sample/val_action_mse_error_pos` 最后约 5.7e-5 m²，即每个轴均方根约 7.5 mm（32 步动作块的平均，越靠后的步误差越大）。

### 5.3 没有记忆，动作块开环执行

- `obs_horizon = 1`：只看当前一帧。松手后分不清"已经插进去了"还是"桌腿躺在桌面上"，就照着示范的流程继续拧。
- `action_horizon = 8`：每个动作块根据一帧图像决定，之后 0.8 s 不再看图像。最后对准时，每 0.8 s 才能修正一次，而老师每 0.1 s 修正一次。
- **推理设置**：`evaluate_model` 原来把去噪步数写死成 4（训练配置是 16，真机 `minimal.py` 用 8）。另外，每个新动作块是用上一个动作块剩下的部分加噪到 t = 50 作为起点（warm start，[diffusion.py:81-88](../src/behavior/diffusion.py#L81-L88)），再从 DDIM 时间表的开头（4 步时是 t = 75）开始去噪。这些设置对精度的影响还没有测过。

### 5.4 训练数据里没有修正过程

- D_synth 只保存了成功的 episode，而且老师几乎不会出现"桌腿顶在桌面上"的情况，所以数据里没有"没进孔就抬起来再对一次"的例子。45 条真机示范也大多一次成功。学生一旦对偏，就到了训练数据里没见过的状态。
- 插入阶段只占整个任务很少的步数。损失函数对 32 步 × 10 维动作平均求 MSE，夹爪只占 1 维，所以"松手时机错了"在损失里代价很小。

### 5.5 仿真本身的差别

剩下的视觉差别会让仿真里的对准误差比真机更大。1249 到 4999 的进步（松手时离孔从 2.6 cm 降到 0.6 cm，验证误差从 1.3e-4 降到 5.7e-5）说明训练更久确实提升了精度。§5.1–5.4 的问题在真机上同样存在。

---

## 6. 下一步

### 6.1 推理设置实验（不需要重新训练）

`evaluate_model` 新加了两个参数：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--inference-steps N` | 4（和原来一样） | 每个动作块的 DDIM 去噪步数 |
| `--action-horizon N` | checkpoint 里的值（8） | 每个动作块执行多少步后重新预测，范围 1 到 32 |

运行时会打印 `Denoising steps: N, actions executed per chunk: M`，可以确认设置是否生效。

用 4999 比较 6 种组合，每种跑 50 条，大约 20 分钟：

```bash
cd ~/ResiP
conda activate resip
CK=outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16
OUT=viz/cotrain-real45-synth488-bf16_fr3cam/sr50_inference.txt

for steps in 4 8 16; do
  for ah in 8 4; do
    r=$(python -m src.eval.evaluate_model --wt-path $CK/actor_chkpt_4999.pt \
          -f one_leg --randomness med --n-envs 50 --n-rollouts 50 --max-rollout-steps 1200 \
          --action-type pos --observation-space image --camera fr3 \
          --inference-steps $steps --action-horizon $ah 2>&1 | grep "^Success rate:")
    echo "4999 steps=$steps action_horizon=$ah: $r" | tee -a $OUT
  done
done
```

成功率差别不大时，可以对最好的组合保存 20 条，用 `scripts/analyze_one_leg_rollouts.py release` 看松手时离孔的距离和进孔的比例，这比成功率更敏感（见附录）。注意 `action_horizon` 变小后，每个 episode 推理次数会增加，用时会变长。

如果在仿真里有改善，真机 `minimal.py` 也要相应修改（第 707–708 行写死了 `inference_steps = 8`、`action_horizon = 8`）。

### 6.2 改训练数据（预计最有效）

1. **老师加噪声生成修正数据**：跑老师策略时往动作里加噪声，让它偶尔偏离，再靠精确状态自己纠正回来。把这些轨迹也渲染进 D'_synth，学生就能学到"没对准就再对一次"。
2. **DAgger**：让学生在仿真里自己跑，在学生实际到达的状态上用老师标注动作，再加入训练（仓库里已有 dagger 相关代码）。相机对齐后这条路更可行，但仍要处理图像风格差别。

### 6.3 改模型结构（需要重新训练，效果不确定）

1. 把全局平均池化换成 spatial softmax 或注意力池化（`src/models/vision.py` 里已有 `SpatialSoftmax` 和 `DualInputAttentionPool2d`）。
2. `obs_horizon = 2`，让模型能看到运动和刚发生的事。

---

## 7. 真机部署相关

- **动作块频率**：每个动作块预测 32 步、执行 8 步；按 10 Hz 算约每 0.8 s 推理一次（1.25 Hz），真机用 8 步去噪。
- **执行频率不是严格的 10 Hz**：`minimal.py` 里的 `precise_wait` 被注释掉了。每一步实际耗时 = 发送目标 + meshcat 绘图 + 动作块内的 `sleep(0.025)` + 读相机和机械臂状态；每个动作块的第一步还要加上推理时间。按代码估计约 12–16 Hz，没有实测。夹爪每切换一次会阻塞 1.5 s。训练数据是严格 10 Hz 录的，建议先实测，再考虑恢复 `precise_wait`（见 [4_REAL_ROBOT_FR3_GUIDE.md](4_REAL_ROBOT_FR3_GUIDE.md) §7）。
- 真机先测 epoch 4999。测试时重点看松手前桌腿有没有对准孔，以及桌板有没有推到位（§3.1 显示策略依赖"桌板到位"才进入下一步）。

---

## 附：分析方法

统计用 [scripts/analyze_one_leg_rollouts.py](../scripts/analyze_one_leg_rollouts.py)，输入是用 `--save-rollouts --save-failures` 保存下来的 rollout pkl 目录（会递归查找 `success/` 和 `failure/`）：

```bash
R=data/raw/diffik/sim/one_leg/rollout/med
DEMO=$R/ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth

# §3：推桌板和夹桌腿（phase_check.txt 的格式），--reference 打印示范的中位数
python scripts/analyze_one_leg_rollouts.py phases $R/<rollout 目录> --reference $DEMO
# §4：夹起后第一次松手时桌腿的位置，以及是否进了孔
python scripts/analyze_one_leg_rollouts.py release $R/<rollout 目录>
python scripts/analyze_one_leg_rollouts.py release $DEMO --max-eps 30     # 示范作为对照
# 运动概况：episode 长度、奖励、末端移动距离和高度、各零件最大位移
python scripts/analyze_one_leg_rollouts.py summary $R/<rollout 目录>
```

脚本读取每一步的 `parts_poses`（零件 0 = 桌板，零件 4 = 要装的桌腿，AprilTag 坐标系，z 朝下）和动作的夹爪维度（≥ 0 合上，< 0 张开）：

- **桌板推完的时间**：从这一步之后，桌板和"夹起桌腿那一刻（没夹起则取 episode 结束时）的位置"相差不超过 5 mm。
- **夹起桌腿**：桌腿比初始位置高出 3 cm 以上的第一步。
- **松手**：夹起之后，夹爪指令第一次从 ≥ 0 变成 < 0 的那一步。此时记录桌腿相对桌板的位置、离最近孔的水平距离（孔取 (±5.5, ±5.7) cm）和倾斜角。
- **进孔**：桌腿离孔不超过 0.5 cm，且 z 高于 −5.8 cm。

做完 1249 和 4999 分析后，rollout 数据已经去掉图像，只保留状态和动作，放在 `data/raw/diffik/sim/one_leg/rollout/med/pi_real_release/`（36 MB）。
