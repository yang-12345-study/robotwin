# RoboTwin 操作实验第一阶段

## 首要假设

在同一布局、相同历史和相同动作预算下，模型能否看出哪一段控制会完成目标？独立地，观察动作前后两帧是否足以识别任务完成？先测这两个问题，再考虑用它们监督 PPO。触觉另行研究。

## 本次交付边界

本地已通过 `python -m unittest -v test_pipeline`。测试使用合成环境、模拟模型响应和真实 SB3 PPO，检查视频与轨迹写入、三候选配对、分角色评分、概率校验、终止优先级、64 步参数更新和重载一致性。本机 Gymnasium 1.0.0、SB3 2.4.0、PyTorch 2.12.0+cpu。OpenAI SDK 安装在本地 `.sdk/`，可构造客户端。没有实跑 RoboTwin 或 Qwen3-VL。不要把测试输出当论文结果。

## 复现实验顺序

以下从 `vlm_rl` 目录运行。保持 `../RoboTwin` 和本目录并列。各阶段使用独立 Python 环境。仿真端参考 [RoboTwin 安装说明](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) 和本地仓库固定版本。先确认 XPolicyLab 子模块与主仓库记录一致。官方安装脚本可能改变子模块版本，应记录实际提交。`../RoboTwin/assets/_download.py` 只请求背景、机械臂和物体包，无需 50 个任务的演示数据。

```bash
# 仿真专用环境，以下为待验证的 Linux 安装与采集命令
cd ../RoboTwin
git submodule update --init --recursive XPolicyLab
bash scripts/_install.sh
bash scripts/_download_assets.sh
python -m pip install 'stable-baselines3==2.4.0' 'gymnasium==0.29.1'
python -m pip check
python scripts/test_render.py
cd ../vlm_rl
python collect.py adjust_bottle --seed 0 --horizon 12
python collect.py stack_blocks_two --seed 0 --horizon 12
python collect.py handover_block --seed 0 --horizon 12
```

采集调用官方 `demo_clean`、`play_once()` 和 `_take_picture` 回调。每个样本含 `expert/` 和 A、B、C 三个回放目录，保存头部相机 PNG、15 fps 预览视频、`states.npz` 的控制目标向量和成功标志。预览帧率不代表物理时间。`case.json` 记录回放前缀、候选序列、执行长度和实际成功标签。专家采样记录为驱动目标，不能视为实测编码器值或所有物理子步的完整控制日志。原生 `take_action` 内部插值后可能提前成功。

首轮取专家首次成功前 12 个采样间隔。用原目标、保持、半幅三个序列，按种子打乱编号。同种子分别重置后重放前缀，核对切点控制向量和像素。前缀已结束、图像不匹配、超时导致的未完整窗口以及专家失败都不产生 case.json。保留已有轨迹供排查。重新采集指定新 `--out`，避免覆盖。相同图像和控制量不能保证所有隐藏物理量完全一致。

```bash
# 独立教师环境，模型卡见下方
python -m pip install vllm transformers
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8000
```

[Qwen3-VL 模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)。客户端默认使用 `http://127.0.0.1:8000/v1`，支持 `VLM_URL`、`VLM_MODEL`、`VLM_KEY`。离线评测指用已录制轨迹评测，仍需可用推理服务。只将图像发送给指定模型服务。将 `cases/` 复制到客户端时保留目录结构。

```bash
# 客户端环境，已有依赖时无需重复安装
python -m pip install openai numpy gymnasium
python offline.py cases prediction.jsonl --role predict
python offline.py cases visual.jsonl --role visual
python offline.py cases judge.jsonl --role judge
python offline.py cases choice.jsonl --role choice
```

| 入口 | 允许输入 | 检验内容 |
|---|---|---|
| predict | 任务、至多两张历史帧、当前图像和控制目标、候选序列 | 窗口内成功概率。禁止未来帧、实际执行长度与结果入模 |
| visual | 任务和前后两帧 | 纯视觉结果判别，建议作为判别主结果 |
| judge | 前后帧和真实执行的目标序列 | 检查额外动作证据。成功会提前停止，序列长度可能泄漏标签 |
| choice | 候选及预测概率 | 重跑预测并由同一模型选编号，对照直接取最高概率和均匀随机 |

默认 `--role all` 共用一次预测，任一响应错误则整组标记无效并返回非零退出码。分角色运行可隔离故障。日志含输入提示、图像路径、模型原始回答、调用耗时、逐布局结果和末行汇总。固定阈值 0.5。按任务报告正负样本量、准确率、均衡准确率、Brier 分数和误报成功数。单一类别的均衡准确率留空。选择只在同时存在成功和失败的布局上计算。缺失或异常样本须单列，包括未产出 case.json 的采集失败。

## 解释结果时的限制

- 当前真值仅为原生任务是否成功。窗口内未完成不等于动作有害。模型给出的失败原因未经独立标注，暂不能报告阶段定位准确率。
- 切点集中在成功附近。保持和半幅可能让模型单靠动作幅度猜中。正式研究应增加动作量匹配的失败候选、打乱图像、只看动作和只看末帧对照。按布局划分调试与测试集，按布局计算置信区间。若只看动作与完整输入效果相同，不能据此证明视觉预测有效。
- 先比较预测与无信息基线，再比较选择与直接 argmax。若判别有效而预测偏弱，先研究事后监督。若两者均弱，先核查相机遮挡、候选表示和标签时间对齐。

## Pure PPO

```bash
python train_ppo.py adjust_bottle runs/bottle_s0 --steps 1024 --seed 0 --eval 5
```

`robotwin_env.py` 使用 ALOHA 14 维关节驱动目标和夹爪开度，单步下发绝对 qpos。输入为归一化增量，臂关节每步最大 0.04 rad，夹爪最大 0.1，夹爪范围 [0,1]。没有额外做机械臂关节限位投影。成功奖励 1，其余 0，达到步数上限为截断。RGB 保存在 `env.rgb`，首版 MLP 学生没有图像或物体状态，只适合验证训练链路。正式比较应增加可见场景观测，保持各组学生输入等价。输出 `policy.zip` 和 `evaluation.json`。1024 步为短测，评估布局从 1000000 开始，正式实验应预留训练与测试不重叠的种子集合。尚未加入教师损失或教师替换动作。
