# 从小车追逃到双臂操作：VLM 预测、选择与触觉反馈辅助强化学习

**项目交接记录 · 2026 年 12 月 15 日（美国东部时间）**  
研究目标为减少机械臂学会操作所需的环境交互，并检验节省的训练时间能否抵消模型推理开销。目标基准为 RoboTwin 2.0。

## 1. 当前结论

| 工作项 | 状态 | 证据与边界 |
|---|---|---|
| 原始导航方法 | 已查源码 | MuJoCo 轮式机器人追逃。已定位事件预测、候选选择与 PPO 辅助损失 |
| 触觉资产 | 三台均已复核 | 每台保存完整压缩包，SHA-256 与仓库清单一致，Zstandard 检查通过，归档列出 478 个条目 |
| 导航环境 | 已跑一个完整回合 | 零动作小车在第 333 步被捕，环境能正确结束回合 |
| 触觉物理场景 | 已跑两个压缩测试 | 番茄、面包均出现接触和形变。面包卸载后的表现有疑点 |
| RoboTwin | 本地代码已就绪 | 已克隆主仓库和 XPolicyLab。三台指定实验根目录复查时均只见 `tactile_assets`，没有完成基准安装 |
| VLM 辅助操作训练 | 待实现 | 尚未运行图像推理、双臂闭环、策略训练或加速对比 |

**最重要的区别**是已有两套可以分别运行的材料。第一套研究小车怎样预测风险和选择机动，第二套提供机械臂与接触仿真资产。把两者接到 RoboTwin、训练操作策略并证明加速，是新论文要完成的工作。

## 2. 两份材料及版本

### 2.1 轮式机器人源码

- 本地工作区为 `D:\多阶段攻防全部工作\操控`，源码为 [mojoco-source-20261206.tar.gz](./mojoco-source-20261206.tar.gz)。
- 大小为 15,164,440 字节。实测 SHA-256 为 `27c30a47862eb1d70f2cb9196aac76dd08cb43f51c57a190c2350a8870321a63`。
- 对应服务器工程在 `srv-lzhaowang` 的 `/data/lzhaowang/mojoco_20261214`。本地包与服务器的 `planning.py`、`prediction_protocol.py`、`train_suite.py`、`source/mujoco_env/env.py` 的 SHA-256 前 12 位均相符。未对整个工程逐文件比对。
- 包内 `README.md` 指定正式实验采用服务器版 `source/` 与 `experiments/`。`workspace/` 收录开发历史。`SOURCE_SHA256SUMS` 用于源码核验，`envs/` 保存依赖快照。权重、训练输出、演示和评测数据需另行核实。

### 2.2 触觉资产

| 字段 | 内容 |
|---|---|
| 仓库 | [shuod132/1v2 的备份目录](https://huggingface.co/datasets/shuod132/1v2/tree/main/backup_20261211) |
| 文件 | [backup_20261211/tactile_assets_20261205_v1.tar.zst](https://huggingface.co/datasets/shuod132/1v2/blob/main/backup_20261211/tactile_assets_20261205_v1.tar.zst) |
| 校验依据 | [单文件清单](https://huggingface.co/datasets/shuod132/1v2/resolve/main/backup_20261211/tactile_assets_20261205_v1.tar.zst.manifest.json) 与仓库 LFS 对象摘要 |
| 字节数 | 735,532,398，约 735.53 MB 或 701.46 MiB |
| SHA-256 | `e189267a0447872fc55755ebd44415a65a3cd4760e8a0528306b4df353f32a77` |
| 历史本地备份 | `E:\杨兴硕\1v2\tactile_assets_20261205_v1.tar.zst`。本次未从这个路径读到原件 |
| 实际下载方式 | 直连失败后使用 hf-mirror.com 对应镜像。先前采用的参考哈希有误，现已按仓库清单及 LFS 元数据纠正 |
| 归档性质 | 单个完整文件，三台各持有一份，未分片。478 包括目录等条目 |

工作区的 `entries.txt` 是早期获取清单失败后留下的 HTML 响应，不能用于资产校验。以三台的 `SHA256SUMS` 和仓库清单为准。

## 3. 服务器分工与目录

下表硬件和容量来自前期采样，随共享负载变化。分工是建议，尚未预占 GPU。SSH 别名来自本机已有配置，报告不收录密码或密钥。

| SSH 别名 | 采样硬件与数据盘余量 | 建议分工 |
|---|---|---|
| `srv-hb` | 8 × A100 80 GB，约 135 GiB 可用，根盘仅约 4.2 GiB | 教师模型推理、训练。缓存和临时文件放数据盘，先复查显存 |
| `srv-lzhaowang` | 8 × RTX PRO 5000 72 GB，约 498 GiB 可用 | 原工程复查、接口开发、CPU 物理验证。已有较多任务 |
| `srv-vpn-36-51`，172.18.36.51 | 本次可见 7 × RTX 4090 24 GB，约 80 TiB 可用 | 基准资产、仿真采样、多种子实验。历史记录为 8 卡，排程前重新核对并确认 VPN |

**已验证的完整压缩包所在目录**如下，均包含同名归档与 `SHA256SUMS`。

```text
srv-hb            /data/hb/robotwin_vlm_rl_20261216/tactile_assets/
srv-lzhaowang     /data/lzhaowang/robotwin_vlm_rl_20261216/tactile_assets/
srv-vpn-36-51     /data/zhaowang/robotwin_vlm_rl_20261216/tactile_assets/
```

目录名中的 `20261216` 是服务器已有命名。只有 lzhaowang 的 `smoke/` 按需展开了番茄和面包场景。没有核验另外两台上的解包后闭环任务。

在本机 PowerShell 复核三台副本，远端使用登录用户对应的数据目录。

```powershell
foreach ($server in @('srv-hb','srv-lzhaowang','srv-vpn-36-51')) {
    Write-Output $server
    ssh $server 'cd /data/$USER/robotwin_vlm_rl_20261216/tactile_assets && sha256sum -c SHA256SUMS && zstd -tq tactile_assets_20261205_v1.tar.zst'
    if ($LASTEXITCODE -ne 0) { throw "核验失败 $server" }
}
```

### 可复用的旧项目

`srv-lzhaowang` 上的 `/data/lzhaowang/robot_manipulation_20261202` 包含 MetaWorld 的 `pick-place-v3`、`peg-insert-side-v3`，以及 LIBERO、RoboDojo 相关工作。以下脚本均相对该目录。

| 脚本 | 可以借鉴的部分 |
|---|---|
| `rl_only/concept.py`、`rl_only/plan.py` | 从初始观测提出状态子目标，或从演示选阶段与参考坐标系 |
| `rl_only/semantic_menu.py`、`rl_only/menu_repair.py` | 从有限的高层候选中选择方案 |
| `rl_only/source_factorial.py` | 对比轨迹来源与关键状态选择方式 |
| `rl_only/contrast_feedback.py`、`rl_only/state_feedback.py` | 比较成功和失败轨迹，按阶段选择奖励关注量 |
| `rl_only/reward_confirmation.py` | 检查模型设计的奖励与固定模板是否实际等价 |

`srv-hb` 的 `/data/hb/robot_sdrl_libero` 包含 LIBERO、OpenVLA、专家数据及评测工程。上述旧项目仅作实现参考，已有结果不能计入 RoboTwin 成绩。

## 4. 原工作如何预测、判别和学习

### 4.1 场景与信息流

测试场景中，一辆全向轮小车要在方形场地抵达目标，同时避开两辆追车并留在场内。捕获半径 0.6 m，目标半径 0.3 m。单个策略步为 0.05 s。原工程的教师配置指向 Qwen3-14B，已查接口输入是传感器数值、速度、边界、短时历史和候选描述。未发现这条预测路径要求输入图像，因此应称为语言模型教师。

1. **生成候选。** 学生先提出当前动作。规划代码评估维持当前动作的风险，必要时从八个方向中筛出至多两个替代机动。K 表示不启用新计划，A、B 表示可用的替代方案。
2. **预测后果。** 对各候选分别估计未来 3 秒最先发生的事件。候选描述中，维持方案延续当前运动，替代方案先朝指定方向运动 1 秒，再向目标运动 2 秒。预测窗口不等于实际连续执行时长。
3. **选择方案。** 教师比较目标进展、场地余量及追车风险，可保留 K。预测协议允许返回每个候选的事件与最终选择。另有只返回选择字母的接口。
4. **向 PPO 提供监督。** 已检查的训练分支会保存教师标签、有效掩码、学生提议动作和实际动作，在有效样本上加入方向模仿损失。预测探针、选择接口和训练分支分别存在，尚未复现一次将它们全部串联的训练。

| 概念 | 回答的问题 | 原代码中的可查证输出 |
|---|---|---|
| Predictor 预测器 | 执行这个候选会怎样，何时发生 | `oob` 越界、`caught` 被捕、`goal` 到达、`none` 窗口内无终止、`uncertain` 不确定。事件时间分为 (0, 1] 秒和 (1, 3] 秒 |
| Selector 选择器 | 选哪个候选，是否维持原动作 | `choice`，映射到 K 或可选机动 |
| Discriminator 判别器 | 已经执行的动作是否真的达到了阶段目标 | 新操作方案拟增加的事后判断。现有候选选择本身不能证明存在独立训练的二分类器或 GAN 判别器 |

### 4.2 源码定位

以下路径相对 `experiments/tie_comparisons_20261203/code/`。

| 文件 | 阅读重点 |
|---|---|
| `planning.py` | `score`、`risky`、`proposal`、`messages`。几何估计是辅助量，不能当未来真值 |
| `prediction_protocol.py` | `prepare` 与 `parse`，检查候选集合、事件及时间标签。含无历史、打乱历史、去预测特征、排列变化和仅当前观测等对照 |
| `train_suite.py`、`train_plan.py` | 教师查询、动作记录、有效掩码和 `direction_loss` |
| `learned_predictor.py`、`run_learned.py` | 学习式预测器的后续核查入口，本文未重新训练 |
| `evaluate_suite.py`、`evaluate_matrix.py`、`report_suite.py` | 评测与汇总入口，使用前检查原路径和依赖 |

物理后端在 `source/mujoco_env/`。`experiments/anticipatory_probe_20261130/` 保留早期预测探针。比较标签形式时可再查 `experiments/comparison_completion_20261205/`。

## 5. 触觉资产能支持什么实验

包内 README 将其定义为 Blender 审阅版 v1，同时包含物理仿真文件、脚本和历史验证记录。视觉展示、台架物理、机器人闭环成功需要分别验证。

| 场景 | 归档中的材料 | 适合研究的问题 |
|---|---|---|
| 轻抓与压缩 | `assets/tomato/`、`assets/fresh_loaf/`、纸杯、软杯 | 接触、夹持稳定性、过度形变 |
| 机器人触觉 | `assets/piper/piper_tactile.xml`、`assets/piper/piper.xml` | 左右夹指接触分布和时序变化 |
| 精密插接 | PCB、连接器、内存条、SSD、线缆和 USB-C 配合件 | 对准、接触、卡滞、退回重试 |
| 倾倒 | 瓶、杯及历史液体测试记录 | 是否抓稳、是否倾倒到目标容器 |
| 纸张与书写 | 书、纸张、笔及相关 Blender 工程 | 接触与滑移、薄物体交互 |

- **资产作者的历史记录**给出 PiPER 夹爪 24 个触觉通道，单点探针的目标通道约 0.112 N。本轮未重做该探针测试，也未验证所有通道。不能把这组数值写成本轮测量。
- `evidence/` 中的原始验证与本轮 `smoke/hold.log` 是两套记录。番茄原始记录说明参数采用假设值，压板轨迹预设。未做真实材料标定。原文还记录了金属笔几何非水密警告。
- `src/contact_tests.py`、`src/fixtures.py`、`src/robot.py`、`src/physx_smoke.py` 是原资产的物理验证入口。完整解包后可在根目录执行 `sha256sum -c evidence/delivery.sha256` 检查内部交付文件。本轮只做了外层归档验证与两个场景试跑。
- 如需再分发资产，追溯 `evidence/sources.json`、`src/sources.py` 和各模型的 `source.json`。README 提及 Synthesis、NVIDIA SimReady 与 Poly Haven 等来源。

## 6. 实测记录与复跑方式

### 6.1 小车 1 对 2，零动作基线

在 `srv-lzhaowang` 使用原工程 student 环境，`seed=42`，难度 0.5，模式 `model1`，场景 `ood_tight_gate`。观测维数 29，输入为三维全零动作。第 333 步环境终止，即 16.65 秒仿真时间。`done_caught=True`，到达、越界、超时均为 False。该结果确认物理循环与被捕终止条件可用。未调用教师，未使用训练后策略。

登录 `ssh srv-lzhaowang` 后运行以下 Bash 命令。

```bash
cd /data/lzhaowang/mojoco_20261214
source use_mojoco.sh student
cd source
python -B - <<'PY'
import numpy as np
from mujoco_env.env import MjPursuitEvasionEnv
env = MjPursuitEvasionEnv(num_pursuers=2, difficulty=0.5)
try:
    obs, info = env.reset(seed=42)
    print("observation", obs.shape)
    for step in range(1, 1201):
        obs, reward, terminated, truncated, info = env.step(np.zeros(3))
        assert np.isfinite(obs).all() and np.isfinite(reward)
        if terminated or truncated:
            print(step, terminated, truncated,
                  {k: v for k, v in info.items() if k.startswith("done_")})
            break
finally:
    env.close()
PY
```

### 6.2 番茄与面包压缩台架

测试使用原始 `compression_fixture.xml`，通过预设压板运动施加载荷。量测对象为柔性网格所有顶点的最大与最小 Z 坐标之差。它是整体高度，不能直接换算成触觉力或材料损伤。

| 对象 | 加载前 mm | 受压 mm | 卸载后末帧 mm | 加载时高度下降 | 接触计数步数 |
|---|---:|---:|---:|---:|---:|
| 番茄 tomato | 47.920 | 45.721 | 48.278 | 2.199 mm，约 4.59% | 615 |
| 面包 fresh_loaf | 50.328 | 45.839 | 38.203 | 4.490 mm，约 8.92% | 489 |

测试条件如下。

- 每个场景 1,600 步，每步 0.0004 秒，共 0.64 秒仿真时间。压板最大下移 15 mm。脚本按从零开始的序号在 299、950、1599 取样。压板回到初始位置后仅观察约 0.08 秒。
- 接触计数为当前步存在涉及几何体编号 1 的接触，按步计数。它不等于独立接触事件数，也不等于 PiPER 触觉通道读数。
- 两个场景均满足时间推进正确、有接触、位置数值有限、无引擎警告、受压高度小于加载前高度。脚本没有要求卸载后回到原高。
- **异常待查**。面包末帧比受压状态还低。需要延长卸载观察时间、查看网格姿态与侧向运动、核对压板接触对并记录力与高度曲线。仅凭末帧无法区分继续形变、姿态变化、数值问题或永久形变。
- 原有 MuJoCo 3.3.5 无法解析 `integrator="discrete"`。临时换积分器后出现 QACC 不稳定，相关结果弃用。有效数据来自隔离目录的 MuJoCo 4.1.0 和原始 XML。原训练环境没有升级。

在 `srv-lzhaowang` 复跑。以下命令输出到终端，保留旧日志。

```bash
cd /data/lzhaowang/mojoco_20261214
source use_mojoco.sh student
cd /data/lzhaowang/robotwin_vlm_rl_20261216/tactile_assets/smoke
cat hold.log
PYTHONPATH="$PWD/runtime41" python -B hold.py
```

`press.py` 与 `native.log` 对应较短的 450 步初测。上表只使用 `hold.py` 与 `hold.log`。`press.log` 对应早期不稳定尝试，不用于统计。

## 7. 新论文方案（待实现）

### 7.1 研究问题

在相同任务、低层策略、训练布局和交互预算下，视觉语言模型能否用**动作前的后果预测**减少无效尝试，再用**动作后的结果判别**纠正错误判断？加入触觉后，能否更准确地区分视觉相似的成功与失败？把所有模型开销算入后，训练是否仍更快？

### 7.2 建议的控制流程

1. 初期只让 PPO 或同一套候选生成器提供有限的短动作片段，包括维持原动作。所有对照组共享生成器。记录执行前图像、语言指令、关节状态和可用的历史信息。
2. 预测器对每个候选输出预期事件、时间窗口和不确定性。操作任务先按动作片段长度设窗口，另做窗口敏感性测试。不要直接照搬小车的 3 秒。
3. 选择器利用预测给出候选排序，可以拒绝干预。模型超时、输出无效或证据不足时回退到原策略。记录模型建议、实际执行动作及回退原因。
4. 执行后，判别器读取前后帧以及允许使用的接触历史，判断阶段是否完成、是否滑移或卡住。判别输出可先用作辅助分类监督，保留环境原生奖励与终止。若改为奖励塑形，单列对照组。
5. PPO 根据实际采样数据更新。若教师替换了采样动作，必须保留来源，避免把教师动作当成学生按原概率采样的动作直接用于 PPO 更新。可先将教师标签用于独立辅助损失。
6. 测试时分别报告关闭教师的学生策略和在线教师辅助策略。前者衡量是否促进学习，后者衡量推理时辅助效果。

**示例：夹持番茄。** 当前图像中两指包围果实，候选为继续闭合、保持、轻微松开。预测器估计各候选是否能稳定夹持或造成过量形变，选择器决定执行哪一个。执行后，判别器结合接触变化和短时抬升后的相对位移，判断物体是否随夹爪移动。若视觉显示夹住却持续滑落，应记录为抓取失败。力与形变阈值需要单独标定。

### 7.3 场景对应

| 操作阶段 | 执行前预测 | 执行后判别 | 需要的独立验证信号 |
|---|---|---|---|
| 接近 | 候选会不会偏离目标 | 是否到达预抓位置 | 末端与目标相对位姿 |
| 抓取 | 能否建立稳定接触 | 空抓、单侧接触或稳定夹持 | 接触对、物体随手移动 |
| 搬运 | 是否可能滑落或过度挤压 | 物体是否相对夹爪滑动 | 相对位移、网格形变 |
| 双臂交接 | 接收手何时可以承重 | 释放后是否由另一只手持有 | 双手接触时序和物体高度 |
| 插接 | 哪个微调更可能完成对准 | 已插入、未对准或卡滞 | 插入深度、姿态及接触变化 |
| 放置 | 释放后是否可能偏移 | 物体是否稳定停留 | 基准原生成功判据 |

仿真器真值可以用于离线核验预测与判别。若模型在线读取了物体真实位姿等额外信息，须单独报告，防止与仅使用图像的组别混淆。

## 8. RoboTwin 接入与实验设计

本地 [RoboTwin README](./RoboTwin/README.md) 对应主仓库提交 `11702113eb0ef07d57222e2de88770d020b925c5`，XPolicyLab 子模块提交 `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`。本机检查时默认 Python 为 3.12.10，命令行未找到 Conda。完整仿真环境尚未验证。

1. 先在 172.18.36.51 的个人目录建立隔离环境，核对 [依赖](./RoboTwin/scripts/requirements.txt)、渲染和机器人资产。先试 `demo_clean` 的 `adjust_bottle`，再做 `stack_blocks_two` 和 `handover_block`。
2. 对每个任务先跑官方专家回合，验证观测、动作、结束原因和成功判定。再做随机策略和纯 RL。示范数据采集和 XPolicyLab 评测不能代替在线 RL 训练循环。
3. [handover_block.py](./RoboTwin/envs/handover_block.py) 的 `check_success` 检查箱子和目标功能点的 X、Y 误差各小于 3 cm，Z 误差小于 1 cm，并要求右夹爪张开。交接中间阶段可单独分析，最终成绩保留官方定义。
4. 数据配置在 `env_cfg/task_config/`，采集入口为 `collect_data.sh`，评测入口为 `scripts/eval_policy.sh`。读取离线 HDF5 时使用仓库的 `decode_image_bit`，避免新旧图像格式的颜色通道问题。
5. **两条实验线分别报表。** RoboTwin 保留标准场景和指标。MuJoCo 单独验证 PiPER、柔性物体和触觉扩展。将 MuJoCo XML 迁移到 RoboTwin 的 SAPIEN 环境前，需要重新校验碰撞几何、关节、接触模型与传感器。当前没有证据说明该包能直接作为官方任务加载。

### 8.1 最小对照组

| 组别 | 干预 | 要回答的问题 |
|---|---|---|
| A 纯 RL | 原生奖励、无教师 | 基准学习速度 |
| B 预测辅助 | 预测作为辅助训练目标，无教师替换动作 | 预测是否改善表示或样本效率 |
| C 判别辅助 | 仅用执行后阶段判别监督 | 事后反馈是否有用 |
| D 预测与判别 | B + C，共用同一学生策略 | 两种监督是否互补 |
| E 加入选择 | D + 基于预测的候选选择 | 在线选择带来多少额外收益 |
| F 加入触觉 | E + 触觉输入 | 触觉能否消除视觉歧义 |

E 与 F 只能在同一套支持触觉的物理任务上配对，E 屏蔽触觉。原先合并的判别和选择在这里拆开，便于归因。补充随机候选、几何规则、纯状态语言模型、打乱历史或预测、等调用预算对照。训练布局和测试布局隔离。

### 8.2 如何判断是否真的加速

- 每个任务固定环境步数、重置分布、策略容量、候选数和评测间隔。初步建议至少 3 个配对随机种子。正式实验前固定成功率阈值与持续达到阈值的规则。
- 记录原生成功率、成功率随环境步数的曲线、曲线下面积和达到阈值的步数。未达阈值时标为预算内未达，单列比例，不能只比较成功种子。
- 样本加速比 = 基线达标步数 ÷ 方法达标步数。时间加速比 = 基线达标总耗时 ÷ 方法达标总耗时。只有两组可比且均达标时才给比值。分别统计模型加载、推理、等待、仿真、训练和评估。跨硬件耗时不直接比较。
- 预测器记录事件准确率、分事件召回率及不确定比例。判别器关注误报成功率、漏报率和失败阶段。选择器记录干预率、回退率及与随机选择的差异。单条真实轨迹只能验证已执行候选，其他候选需从同一快照分支重放，并计入额外仿真成本。
- 每条轨迹至少保存任务、配置、代码版本、模型版本、随机种子、回合与步号、观测引用、候选、预测、选择、实际动作、阶段判别、原生奖励、成功标记、终止原因及延迟。保存逐种子结果和不确定区间。

## 9. 下一步验收清单

- [x] 三台服务器核验归档字节数、摘要与可解压性。
- [x] 核对原工程关键源码，跑通 1v2 零动作回合。
- [x] 在 MuJoCo 4.1.0 跑通两个压缩台架。
- [ ] 延长面包卸载测试并记录力、姿态与形变时间序列，复核 PiPER 24 通道。
- [ ] 跑通一个 RoboTwin 原生任务的重置、执行、成功判定和可复现录像。
- [ ] 验证纯 PPO 的参数更新、保存重载和独立评测。
- [ ] 接入真正读取图像的模型，分别核验预测、选择与执行后判别。
- [ ] 按相同预算跑配对实验，再决定能否写出加速结论。

**当前可以报告的结果**为三份资产副本通过校验、追逃回合正常终止、两个柔性体台架在指定版本上可运行。尚无 RoboTwin 任务成功率、VLM 预测准确率、触觉抓取成功率或强化学习加速倍数。
