<div align="center">
  <h1 align="center">R2V2 双机器人搬箱与三瓶上架</h1>
  <p align="center">
    <span>🇨🇳 中文</span> | <a href="README.md">🌎 English</a>
  </p>
</div>

<p align="center">
  <strong>1 号搬箱并退回待机，2 号从箱中逐瓶取货、转运并放上货架。</strong>
</p>

---

## 当前交付

在同一个 MuJoCo 场景中，1 号使用 Reach 取放箱、DR025 Loco 负载行走。2 号接手后，使用 DR025 Loco 控制腿腰、双臂 IK 取放三瓶。完整仿真历时 329.981 秒，结束时三瓶均由货架独立承重，双手已撤离。

- **看演示**　[下载 1080p 高清版](https://github.com/QiuQiuCave/Postman_Deploy/releases/download/dr025-dual-demo-1080p/dual-dr025-three-bottle-1080p-4x.mp4) · [观看 720p 版](docs/media/dual_dr025_4x.mp4)（均为 4 倍速，84.52 秒）
- **复现流程**　[中文运行与渲染说明](docs/r2v2_dual_three_bottle.md) · [仿真入口](deploy_mujoco/r2v2_dual_three_bottle.py) · [双机协作控制](src/r2v2_deploy/tasks/three_bottle/dual_robot.py)
- **模型与渲染**　[DR025 Loco 推理权重（ONNX）](policy/r2v2_skills/dr025_nolinvel/policy.onnx) · [视频渲染脚本](tools/render_dual_robot.py)

## 其他部署流程

单机器人 **三瓶正手取放** 从放箱完成处连续执行取出、运输、上架和撤手，三瓶全程左手、零换手，251.90 秒。代码、场景、断点、50 Hz 示范和原速／四倍速视频均随 Git 提供，见
[三瓶正手取放说明](docs/r2v2_forehand_three_bottle.md)。

原有 **完整三瓶 Loco＋IK 流程** 包括搬箱、三瓶取出运输上架、两次回程和最终撤离。
运行代码、模型、901.80 秒的完整 50 Hz 示范和四倍速视频均随 Git 提供，见
[三瓶完整流程说明](docs/r2v2_three_bottle.md)。

Loco / Reach 的 PT、ONNX、配置和调用说明已随 Git 提供，见
[2026-10-26 权重交接包](policy/r2v2_skills/20261026/README.md)。
其中列出了各模型的接口、来源和调用方式。

已跑通的 **Loco 行走 → Reach 抓可乐 → 持物后退 → 第二桌放置** 见
[闭环说明](docs/r2v2_loco_cola.md)。新 CONTACT 分支以独立模块并行接入，
不替换该 FSM、策略或环境。安装前先读
[CONTACT 整合与双环境说明](docs/contact_delivery_integration.md)。
根目录 `pyproject.toml` 仍是旧 G1 环境，不能用它安装 CONTACT。

**`r2v2-fsm` 分支的灵巧手测试请先看 [R2V2 手部验证说明](docs/r2v2_hand_validation.md)。**
该入口不需要 G1 策略或 Unitree SDK；原有 G1 入口尚未完成 R2V2 接线。
75° 手型的轨迹、圆柱相对位姿及后续全身接入约定见
[抓取 FSM 交接记录](docs/r2v2_grasp_fsm_handoff.md)。
新整机的策略接入、复现命令及验收结果见 [Reach 部署说明](docs/r2v2_reach_deployment.md)：
推理对照和 20 秒站立通过，严格的空载平移终点精度验收仍未通过。
后续经用户明确允许绕过 Reach 精度门槛，新增独立的
[台面抓取展示入口](docs/r2v2_tabletop_demo.md)；原严格验收入口不变。

如果是在新的实验部署电脑上由 agent 拉取本仓库并配置环境,请优先阅读:

```text
refer/NewMachine-Agent-Setup-And-SmokeTest.zh.md
```

这份文档覆盖 `uv` 环境、CycloneDDS、Unitree SDK、artifact 验收、MuJoCo
smoke test 和后续 `git pull` 更新流程。当前实际键位以该文档和运行时终端
输出为准。

---

## 📢 关于本仓库

本仓库是基于 [ccrpRepo/RoboMimic_Deploy](https://github.com/ccrpRepo/RoboMimic_Deploy) 的优秀工作进行增强的版本。

### 🙏 致谢

我们衷心感谢原作者为机器人社区做出的杰出贡献。他们的工作为人形机器人的多策略部署提供了坚实的基础。

**原始仓库**: [https://github.com/ccrpRepo/RoboMimic_Deploy](https://github.com/ccrpRepo/RoboMimic_Deploy)

---

## ✨ 新增功能 - GAE_Mimic 集成

我们将 **GAE_Mimic**（通用动作编码模仿学习）这一前沿的动作跟踪和模仿学习策略集成到了本部署框架中。

### 🎯 GAE_Mimic 特性

- **动作重定向**: 从参考轨迹进行高级动作跟踪
- **通用编码**: 使用基于四元数的变换实现鲁棒的动作表示
- **实时执行**: 通过ONNX模型推理实现高效部署
- **多动作支持**: 兼容多种动作数据集（LAFAN1等）

### 🚀 快速开始 - GAE_Mimic

#### 1. 文件准备

在运行 GAE_Mimic 之前，需要手动放置以下文件：

**ONNX 模型**:
- 位置: `policy/gae_mimic/model/`
- 默认文件名: `policy.onnx`

**动作数据**:
- 位置: `policy/gae_mimic/motion/lafan1/`
- 默认文件名: `walk1_subject2.npz`
- 必需的数据格式:
  - `joint_pos`: (帧数, 关节数)
  - `joint_vel`: (帧数, 关节数)
  - `body_pos_w`: (帧数, 身体数, 3)
  - `body_quat_w`: (帧数, 身体数, 4)
  - `body_lin_vel_w`: (帧数, 身体数, 3)
  - `body_ang_vel_w`: (帧数, 身体数, 3)

#### 2. 触发 GAE_Mimic

**在 MuJoCo 仿真中**:
```bash
python deploy_mujoco/deploy_mujoco.py
# 按 Xbox 手柄的 B + L1
```

**键盘控制（无手柄）**:
```bash
python deploy_mujoco/deploy_mujoco_keyboard_input.py
# 输入命令: b+l1
```

**真机部署**:
```bash
python deploy_real/deploy_real.py
# 按手柄的 B + L1
```

#### 3. 键盘命令参考

| 命令 | 功能 | 说明 |
|------|------|------|
| `l3` | 被动模式 | 阻尼保护 |
| `start` | 位置复位 | 恢复默认姿态 |
| `a+r1` | 运动模式 | 行走模式 |
| `x+r1` | 技能 1 | 舞蹈 |
| `y+r1` | 技能 2 | 功夫 |
| `b+r1` | 技能 3 | 踢腿 |
| `y+l1` | 技能 4 | BeyondMimic |
| `b+l1` | **技能 GAE** | **GAE_Mimic** ⭐ |
| `vel x y z` | 设置速度 | 例如 `vel 0.5 0 0.2` |
| `exit` | 退出程序 | 退出仿真 |

---

## 📚 文档

详细的安装、配置和使用说明，请参考：

- **[中文教程](TUTORIAL_zh.md)** - 完整的安装和操作指南
- **[English Tutorial](TUTORIAL.md)** - Complete setup and operation guide
- **[GAE_Mimic 迁移说明](policy/gae_mimic/MIGRATION_NOTES.md)** - GAE_Mimic 集成的技术细节

---

## 🏗️ 项目结构

```
RoboMimic_Deploy/
├── policy/
│   ├── passive/              # 被动阻尼模式
│   ├── fixedpose/            # 固定位置复位
│   ├── loco_mode/            # 运动策略
│   ├── dance/                # 查尔斯顿舞蹈
│   ├── kungfu/               # 武术动作
│   ├── kungfu2/              # 备选功夫
│   ├── kick/                 # 踢腿动作
│   ├── beyond_mimic/         # BeyondMimic 跟踪
│   └── gae_mimic/            # ⭐ GAE_Mimic 跟踪（新增）
│       ├── config/           # 配置文件
│       ├── model/            # ONNX 模型（用户提供）
│       └── motion/           # 动作数据（用户提供）
├── FSM/                      # 有限状态机控制器
├── deploy_mujoco/            # MuJoCo 仿真部署
├── deploy_real/              # 真机部署
└── common/                   # 共享工具
```

---

## 🛠️ 支持的策略

| 策略名称 | 描述 | 状态 |
|---------|------|------|
| **PassiveMode** | 阻尼保护模式 | ✅ 稳定 |
| **FixedPose** | 位控复位 | ✅ 稳定 |
| **LocoMode** | 稳定行走 | ✅ 稳定 |
| **Dance** | 查尔斯顿舞蹈 | ✅ 真机验证通过 |
| **KungFu** | 武术动作 | ⚠️ 仅限仿真 |
| **KungFu2** | 备选功夫 | ⚠️ 仅限仿真 |
| **Kick** | 踢腿动作 | ⚠️ 仅限仿真 |
| **BeyondMimic** | 动作跟踪 | ⚠️ 实验性 |
| **GAE_Mimic** | 高级动作跟踪 | ⭐ 新增 |

---

## ⚠️ 重要注意事项

### 机器人兼容性
- 本框架设计用于**具有三自由度腰部的宇树G1机器人**
- 如果安装了腰部固定件，请按照官方说明解锁
- **建议拆除手掌**以避免舞蹈动作时的碰撞

### 安全指南

⚠️ **重要警告**: 
- **务必在真机部署前充分进行仿真测试（Sim2Sim）**
- **确保采取适当的安全保护措施**（紧急停止装置、安全吊带、清理工作区域）
- **本代码不提供任何安全保证** - 使用风险自负
- 开发者不对使用本软件造成的任何损坏或伤害承担责任

1. **先在仿真中测试**，再部署到真机
2. 按 `F1` 或 `Select` 紧急停止（被动模式）
3. 查尔斯顿舞蹈（R1+X）是真机上最稳定的策略
4. 其他动作**建议仅在仿真中使用**

### 已知限制
- 不直接兼容 Orin NX 平台（请使用 unitree_sdk2 + ROS 方案）
- Mimic 策略在复杂地形上可能无法保证 100% 成功率
- 舞蹈开始/结束时可能需要人工稳定

---

## 🔧 安装

### 快速开始

```bash
# 创建虚拟环境
conda create -n robomimic python=3.8
conda activate robomimic

# 安装 PyTorch
conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-cuda=12.1 -c pytorch -c nvidia

# 克隆仓库
git clone https://github.com/YOUR_USERNAME/RoboMimic_Deploy.git
cd RoboMimic_Deploy

# 安装依赖
pip install numpy==1.20.0
pip install onnx onnxruntime

# 安装 Unitree SDK
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip install -e .
```

详细说明请参见 [TUTORIAL_zh.md](TUTORIAL_zh.md)。

---

## 🎥 视频教程

[观看视频教程](https://www.bilibili.com/video/BV1VTKHzSE6C/?vd_source=713b35f59bdf42930757aea07a44e7cb#reply114743994027967)

---

## 📝 许可证

本项目保持与原始仓库相同的许可证。

---

## 🤝 贡献

我们欢迎贡献！如果您发现问题或想添加新功能，请：

1. Fork 本仓库
2. 创建您的特性分支
3. 提交 Pull Request

---

## 📧 联系方式

关于以下问题：
- **原始框架**: 请参考 [ccrpRepo/RoboMimic_Deploy](https://github.com/ccrpRepo/RoboMimic_Deploy)
- **GAE_Mimic 增强**: 在本仓库中提交 Issue

---

<div align="center">
  <sub>基于 ccrpRepo 的杰出工作用 ❤️ 构建</sub>
</div>
