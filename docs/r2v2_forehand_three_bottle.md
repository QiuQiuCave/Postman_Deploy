# 三瓶正手取放：Loco + IK

从放箱完成的断点开始，连续完成三瓶取出、运输、上架、松手和双手撤离。三瓶全部由左手完成，全程零换手；物理时间 251.90 秒，50 Hz 记录 12,595 帧。

[四倍速视频](../assets/three_bottle/forehand/video_4x.mp4) · [原速视频](../assets/three_bottle/forehand/video_1x.mp4) · [验证记录](../assets/three_bottle/forehand/validation.json)

整理后的入口已完整复现成功结果：12,595 帧的位置、速度、关节目标、手指指令、阶段和时间均逐项相等。

## 运行

在仓库根目录使用 Python 3.12：

```bash
python3.12 -m venv .venv-forehand
.venv-forehand/bin/pip install -r requirements-three-bottle.txt
PYTHONPATH=src:. .venv-forehand/bin/python \
  -m r2v2_deploy.tasks.three_bottle.forehand_delivery \
  --output output/forehand_three_bottle
```

入口直接读取仓库内的场景、放箱断点、控制历史和腕轨迹，复用已有模型。输出包括 `report.json`、`metrics.json`、`states.npz`、各阶段断点及实际使用的源码。

## 场景与轨迹

| 项目 | 设置 |
|---|---|
| 桌面高度 | 0.86 m |
| 箱体长 × 宽 × 沿高 | 0.52 × 0.60 × 0.13 m |
| 瓶高 / 箱内底厚 | 0.12 / 0.005 m；箱沿高于瓶顶 5 mm |
| 货架中层高度 | 1.05 m |
| 上架 X 坐标 | 第一瓶 −0.60、第二瓶 −0.88、第三瓶 −0.40 m |

箱体只向最后一瓶所在侧扩展；第三瓶使用货架近侧空位，减少持瓶行走。第二瓶先沿掌心外侧脱离，再向后收手，然后回程，避免扫到已上架瓶子。

```mermaid
flowchart LR
    A[接近与准备] --> B[下降与闭手]
    B --> C[探提与独立取出]
    C --> D[扶正与收臂]
    D --> E[离桌与运输]
    E --> F[对齐与货架承重]
    F --> G[松手与撤手]
    G --> H{还有瓶子}
    H -->|有| A
    H -->|无| I[三瓶上架完成]
```

Loco 输出腿腰关节目标；双臂使用腕 SE3 目标和有界 IK；手指通过 100 Hz Ruckig 平滑闭合与张开。第三瓶的腕参考包含实际成功轨迹的位姿、IK 姿态种子和阶段时间。物理状态始终由仿真积分推进。

## 代码组织

| 文件 | 职责 |
|---|---|
| `forehand_delivery.py` | 运行入口、配方与资源校验 |
| `forehand_initialization.py` | 场景加载、放箱断点与布局初始化 |
| `natural_pick.py` | 接近、下降、闭手、探提、提取及双臂 IK |
| `natural_delivery.py` | 扶正、运输、上架、释放与回程阶段 |
| `repeat_pick_delivery.py` | 空手回程、下一瓶接近与离桌 |
| `forehand_body_control.py` | Loco、腰部姿态和关节 PD 目标组合 |
| `forehand_grasp_control.py` | 腕目标、握持关系与参考轨迹 |
| `forehand_recording.py` | 物理安全检查、50 Hz 记录与结果保存 |
| `forehand_checkpoints.py` | 完整数值断点保存与恢复 |
| `forehand_state.py` | 初始化和断点共用的数值状态解码 |

以上模块位于 `src/r2v2_deploy/tasks/three_bottle/`。主要轨迹参数在 `assets/three_bottle/forehand/recipe.json`；第三瓶参考在同目录的 `third_wrist.npz`，字段为 `time_s`、`phase`、`wrist`、`arm_qpos` 和 `bottle_position`。

场景几何由同目录的 `scene.xml` 定义。修改桌、箱、架尺寸时，同步更新配方中的对应布局尺寸；上架目标会按实际货架支撑区域校验。

## 示范数据

同目录的 `demonstration_50hz.npz` 保存本次连续三瓶的实际物理状态和执行目标；数组含义与关节顺序见 `DATA_SCHEMA.json`。`manifest.json` 记录运行资源、视频和数据的大小与 SHA-256。原有从初始站立开始的搬箱及三瓶流程仍见 [完整流程说明](r2v2_three_bottle.md)。
