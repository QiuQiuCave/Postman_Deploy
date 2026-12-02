# 双机器人搬箱与三瓶上架

1 号从取箱台搬起装有三瓶货物的箱子，把箱子放到接收台，然后退回取箱区待机。2 号在箱子放稳、1 号撤手让行后上前，依次用左手、左手和右手把三瓶货物转运到货架。两台机器人和所有货物在同一个 MuJoCo 世界中连续运动。

[下载 1080p 高清视频](https://github.com/QiuQiuCave/Postman_Deploy/releases/download/dr025-dual-demo-1080p/dual-dr025-three-bottle-1080p-4x.mp4) · [观看 720p 视频](media/dual_dr025_4x.mp4)（均为 4 倍速，84.52 秒）

## 安装与运行

在仓库根目录使用 Linux 和 Python 3.12。模型、工位场景和控制所需的腕部参考随代码提供。命令会创建新的输出目录，并在物理验收失败时返回非零退出码。

```bash
python3.12 -m venv .venv-three-bottle
.venv-three-bottle/bin/python -m pip install -r requirements-three-bottle.txt
.venv-three-bottle/bin/python deploy_mujoco/r2v2_dual_three_bottle.py --output output/dual_dr025
```

## 控制流程

| 阶段 | 运动控制 | 完成条件 |
|---|---|---|
| 1 号取箱、搬运和放箱 | Reach 控制取箱和放箱。搬运时 DR025 Loco 控制腿腰，双臂保持负载姿态。 | 接收台承重，双手撤离，三瓶在箱内保持直立。 |
| 双机交接 | 1 号退回取箱区，2 号从待机位走到接收台。 | 1 号到达让行位置并站稳，2 号进入取瓶工位。 |
| 2 号取瓶、运输和上架 | DR025 Loco 控制腿腰。双臂 IK 将腕部位姿转换成关节目标，PD 驱动关节，手指采用 100 Hz Ruckig。 | 每瓶由货架独立承重、手部脱离后才计入完成。前两次放稳后空手返回，第三次放稳并撤手后结束。 |

两台机器人分别维护自己的 Loco 观测历史。策略以 50 Hz 运行，输入为 10 个采样周期的 820 维观测，输出为 12 个腿部和 2 个腰部关节的动作。策略的输入省去了**机身线速度反馈**，仍使用陀螺仪角速度、关节位置和速度以及期望运动指令。仿真上层使用工位和机器人位姿及速度做导航、平衡修正和到位判定。

Loco 的姿态指令固定为 `[0.82, 0, 0]`。双臂独立控制时，提供给 Loco 的手臂观测采用训练参考臂姿。取瓶时在 Loco 输出上平滑叠加双膝最多 0.14 rad 的屈膝量，髋、踝各反向补偿一半。第二次空手回程短时增加最多 2° 的腰俯仰目标。Reach 放箱时另有下放深度与腰俯仰限幅。物理接触采用 `noslip_iterations = 0`。验收范围为 MuJoCo 仿真。

## 模型与任务文件

| 文件 | 用途 |
|---|---|
| `policy/r2v2_skills/dr025_nolinvel/policy.onnx` | 两台机器人实际加载的 DR025 推理权重。 |
| `policy/r2v2_skills/dr025_nolinvel/` | 模型关节顺序、输入输出约定、观测历史构造以及 ONNX 推理接口。 |
| `configs/three_bottle/dual_dr025.json` | 搬箱参数、三瓶抓取参考、站位和上架目标。 |
| `scenes/dual_workcell.xml`、`assets/three_bottle/dual/` | 工位基础场景和运行所需的腕部与手臂参考。入口据此构建双机物理场景。 |

ONNX 的 SHA-256 为 `352ae8f61b3cd9200f30ac103f9418aa23c553bbd188114b4574781986be32a6`。控制入口会检查模型文件及对应的参数清单。

## 核对运行结果

打开输出目录中的 `report.json`。成功时 `success` 为 `true`，`shared_placements` 逐瓶给出上架时刻、货架承重和机器人接触数。`states_50hz.npz` 记录时间、位置、速度、任务阶段和终态，`scene.xml` 是对应的双机仿真场景。

在固定依赖版本下，一次完整运行的仿真时间为 **329.981 秒**，共记录 **16,500 帧**。1 号在 99.400 秒放稳箱子并撤手，108.800 秒完成让行。三瓶依次在 177.780、258.560 和 329.980 秒通过上架验收。结束时三瓶各由货架承担约 0.98 N，机器人与瓶身的接触数均为 0。

## 从运行记录渲染视频

完成上述仿真后，在同一台机器上从仓库根目录执行下面的命令。渲染器读取输出目录中的 `scene.xml`、`states_50hz.npz` 和 `report.json`。默认使用 EGL 离屏渲染，需要可用的 OpenGL/EGL 驱动、带 libass 和 libx264 的 FFmpeg，以及显示中文字幕的 Noto Sans CJK SC 字体。Ubuntu 上的 FFmpeg 和字体软件包分别为 `ffmpeg` 和 `fonts-noto-cjk`。

```bash
.venv-three-bottle/bin/python tools/render_dual_robot.py output/dual_dr025 \
  --look lab --view oblique --speed 4 --output output/dual_dr025/dual_dr025_4x.mp4
```

默认输出 1280 × 720。要复现 Release 中的高清版，可用同一份记录按 1920 × 1080 原生渲染。

```bash
.venv-three-bottle/bin/python tools/render_dual_robot.py output/dual_dr025 \
  --height 1080 --speed 4 --output output/dual_dr025/dual-dr025-three-bottle-1080p-4x.mp4
```

左侧是两台机器人的斜前方全景，右侧跟随当前操作。两版都是 25 帧/秒，末尾保留 2 秒货架定格。使用 `--speed 1` 可渲染原速版本，输出文件名请另选新名字。
