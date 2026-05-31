# Pi3X Objaverse Object Multiview Blender Design

**Problem**

当前 `object_multiview` 生成阶段已经有一个 `pyrender` 版本，但用户反馈其结果在不同材质的 Objaverse `glb` 上不稳定：浅色物体容易过曝，深色物体纹理发闷，同时 multipart `glb` 的材质与层级表现也不如 Blender 稳定。用户希望该阶段切换到 Blender/BlenderProc 后端，同时保持独立的 canonical 8 视角物体渲染流程，而不是复用 Front3D 场景脚本本身。

**Boundary**

- 只修改 `ForeHOI` 仓库中的数据生成逻辑
- 不修改 `/mnt/2/projects/Pi3/**`
- 不改动 `pi3x_raw` 序列导出结构
- 不要求与 Front3D 场景脚本共享相机或场景逻辑
- 只要求后端切换为 Blender/BlenderProc，并保持输出契约一致

**Decision**

将 `object_multiview` 渲染后端从 `pyrender` 改为 Blender/BlenderProc。保留当前数据契约：

- `color_*.jpg`
- `aligned_depth_to_color_*.png`
- `mask_*.png`
- `camera_params.npz`
- `meta.json`
- 根目录 `manifest.json`

同时继续保持：

- 使用 Objaverse 原始物体尺寸
- 不做 normalization
- `camera_params.npz` 不包含 `normalization_center`
- `camera_params.npz` 不包含 `normalization_scale`

**Architecture**

新增一个 BlenderProc 专用脚本，例如：

- `pi3x-preproc/blenderproc_render_objaverse_object_multiview.py`

该脚本职责：

1. 导入单个 Objaverse `glb/gltf/obj`
2. 计算原始 bbox center 与包围尺度
3. 按 8 个 canonical cube-corner 视角构造相机
4. 使用简化但稳定的灯光方案渲染 RGB/depth/mask
5. 把中间渲染结果写到临时输出目录
6. 由外层 Python 包装脚本整理成最终 bundle

外层协调脚本保留在：

- `pi3x-preproc/render_objaverse_object_multiview.py`

职责变成：

1. 枚举 `objaverse_assets/*.glb`
2. 构建每个物体的输出目录
3. 调用 BlenderProc 子进程执行单物体渲染
4. 写 `manifest.json`

**Why Not Reuse Front3D Script**

Front3D 场景渲染脚本包含：

- 场景导入
- 物体放置
- 房间/家具背景
- hand/object sequence 对齐

这些都不属于静态 canonical object multiview 的需求。直接复用会引入不必要依赖，也会让边界变脏。

**Camera Design**

相机仍采用 8 个固定 canonical 视角：

- `nnn`
- `nnp`
- `npn`
- `npp`
- `pnn`
- `pnp`
- `ppn`
- `ppp`

相机始终看向原始 bbox center。物体尺寸保持原始尺度，通过 `radius_scale` 调整相机距离。默认继续使用更小一些的 framing，推荐保留：

- `radius_scale = 3.1`

**Lighting Design**

目标不是 cinematic，而是稳定、可读、能看清材质细节。建议：

- 一盏主光，偏前上方
- 一盏辅光，降低阴影硬度
- 一盏背光，帮助轮廓分离
- 一个适度环境光或 world light

避免：

- 过强主光导致浅色纹理冲掉
- 全靠后处理拉亮暗色材质

切换到 BlenderProc 后，优先依赖更稳定的材质与 shading，而不是继续做强烈的后处理曝光补偿。

**Rendering Outputs**

输出内容保持不变：

- RGB：`jpg`
- Depth：毫米制 `uint16 png`
- Mask：二值 `png`
- Camera params：`K`, `T_oc`, `T_co`, `eye`, `target`, `up`, `view_dirs`, `view_names`

**Data Contract**

`camera_params.npz` 仍然只包含：

- `K`
- `T_co`
- `T_oc`
- `eye`
- `target`
- `up`
- `view_dirs`
- `view_names`

明确不包含：

- `normalization_center`
- `normalization_scale`

`meta.json` 仍然包含：

- `asset_key`
- `asset_path`
- `image_size`
- `fov_y_degrees`
- `view_count`
- `radius_scale`
- `camera_radius`
- `bbox_min`
- `bbox_max`
- `bbox_center`
- `bbox_extent`
- `bounding_sphere_radius`
- `coordinate_frame`
- `depth_encoding`

**CLI**

保留现有命令名：

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/cli.py render-object-multiview ...
```

但该命令内部不再直接走 `pyrender`，而是：

- 调 BlenderProc CLI
- 运行新的单物体渲染脚本

**Migration Plan**

由于已经有一个 `pyrender` 版本，需要做以下切换：

1. 保留输出格式和 CLI 名称不变
2. 删除或停用 `pyrender` 专用渲染路径
3. 保留 mesh 枚举、manifest、文件写盘等高层逻辑
4. 用 BlenderProc 子进程替换实际渲染实现

**Validation**

至少验证：

1. 单物体渲染成功
2. multipart `glb` 材质和组件都完整显示
3. `camera_params.npz` 仍无 normalization 字段
4. 小批量 `--max-objects 5` 成功写出 bundle 和 manifest

**Non-Goals**

- 不实现 Pi3 读取兼容
- 不接入 Front3D 背景场景
- 不在本阶段追求 photorealistic studio lighting
- 不保留 `pyrender` 与 BlenderProc 双路径并长期维护
