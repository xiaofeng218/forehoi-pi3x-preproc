# Pi3X Objaverse Object Multiview Design

**Problem**

`pi3x-preproc` 目前已经能导出 `pi3x_raw` 序列级数据，但还缺少 `object_multiview` 对应的静态物体多视角资产。现有 [`pi3x-preproc/README.md`](/mnt/2/data/dataset/ForeHOI/pi3x-preproc/README.md:154) 已经明确这部分应作为独立阶段补齐。

本阶段目标是在 `ForeHOI` 仓库内部，为 `objaverse_assets` 下的每一个物体生成类似 DexYCB `canonical_views_224` 的 8 视角渲染资产，但保持 Objaverse 原始尺寸与原始物体坐标系，不做任何 `normalization_center` / `normalization_scale` 归一化输出。

**Boundary**

- 只修改 `ForeHOI` 仓库中的纯数据生成逻辑。
- 不修改 `/mnt/2/projects/Pi3` 中的任何训练、数据集、调试或模型代码。
- 不回填或改写已有 `outputs/pi3x-pipeline/pi3x_raw` 序列目录。
- 不接入现有 Front3D 场景渲染流程。

**Input Assumptions**

- `objaverse_assets` 已经只包含 ForeHOI 实际使用过的物体，因此可直接枚举该目录下全部物体，无需再从 shard 或 `sequence_meta.json` 反查筛选。
- 物体源文件可能为 `.glb`、`.gltf` 或 `.obj` 等常见格式。
- 当前仓库已经具备 `trimesh`、`pyrender`、`numpy`、`PIL`、`cv2` 等完成离屏渲染所需的依赖。

**Output Contract**

建议新输出根目录：

`/mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw`

每个物体生成一个子目录：

```text
object_multiview_raw/
  manifest.json
  <asset_key>/
    color_000000.jpg
    color_000001.jpg
    ...
    color_000007.jpg
    aligned_depth_to_color_000000.png
    ...
    aligned_depth_to_color_000007.png
    mask_000000.png
    ...
    mask_000007.png
    camera_params.npz
    meta.json
```

其中：

- `color_*.jpg`：RGB 渲染图
- `aligned_depth_to_color_*.png`：`uint16` 毫米制深度图
- `mask_*.png`：二值前景 mask
- `camera_params.npz`：仅包含相机参数与视角定义，不包含任何 normalization 字段
- `meta.json`：记录物体级元信息
- `manifest.json`：记录整批运行结果

**Camera and View Design**

采用与 DexYCB canonical view 一致的 8 个立方体角点视角顺序，以降低未来 Pi3 侧对齐成本。视角顺序固定为：

- `nnn`
- `nnp`
- `npn`
- `npp`
- `pnn`
- `pnp`
- `ppn`
- `ppp`

每个视角都看向物体的 axis-aligned bbox center，但这只用于构造观察位姿，不对 mesh 做中心平移或缩放修改。

**Raw-Scale Policy**

这是本设计最关键的约束：

- 不执行 bbox center 平移归一化
- 不执行最大边长缩放到单位立方体
- 不输出 `normalization_center`
- 不输出 `normalization_scale`
- 深度值保持物体原始尺寸对应的真实米制关系
- 相机外参 `T_oc` / `T_co` 相对于原始物体坐标系定义

**Adaptive Camera Radius**

由于不归一化，不同物体尺度差异会很大，因此不能使用固定半径。设计采用：

1. 从原始 mesh 顶点计算：
   - `bbox_min`
   - `bbox_max`
   - `bbox_center`
   - `bbox_extent`
2. 以 `bbox_center` 为中心，计算顶点到中心的最大距离，得到 `bounding_sphere_radius`
3. 设置：
   - `camera_radius = max(min_camera_radius, radius_scale * bounding_sphere_radius)`

推荐默认值：

- `radius_scale = 2.4`
- `min_camera_radius = 0.05`

这样既保持原始尺寸，又尽量保证物体完整入镜。

**Rendering Backend**

渲染后端使用当前环境中已经可用的 `pyrender.OffscreenRenderer`。这与 Pi3 DexYCB canonical view 生成工具的实现路线一致，但这里不复用其“归一化 mesh”步骤。

渲染内容：

- RGB：带材质渲染，背景纯黑
- Depth：渲染器原始深度，保存为 `uint16` 毫米制 PNG
- Mask：直接由 `depth > 0` 生成

**Data Files**

`camera_params.npz` 建议保存：

- `K`
- `T_co`
- `T_oc`
- `eye`
- `target`
- `up`
- `view_dirs`
- `view_names`

明确不保存：

- `normalization_center`
- `normalization_scale`

`meta.json` 建议保存：

- `asset_key`
- `asset_path`
- `image_size`
- `fov_y_degrees`
- `view_count`
- `radius_scale`
- `min_camera_radius`
- `camera_radius`
- `bbox_min`
- `bbox_max`
- `bbox_center`
- `bbox_extent`
- `bounding_sphere_radius`
- `coordinate_frame`
- `depth_encoding`

根目录 `manifest.json` 建议保存：

- `generated_count`
- `failed_count`
- `entries`

每个 entry 记录：

- `asset_key`
- `asset_path`
- `output_dir`
- `status`
- `error`

**Module Layout**

建议新增：

- `pi3x-preproc/render_objaverse_object_multiview.py`

建议修改：

- `pi3x-preproc/cli.py`
- `pi3x-preproc/README.md`

建议在新脚本中定义：

- `iter_objaverse_asset_paths`
- `load_raw_objaverse_mesh`
- `generate_canonical_view_specs`
- `build_camera_intrinsics`
- `compute_raw_object_stats`
- `render_object_multiview`
- `save_render_bundle`
- `render_dataset_object_multiviews`

**CLI Contract**

新增命令：

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/cli.py render-object-multiview \
  --objaverse-root /mnt/2/data/dataset/ForeHOI/objaverse_assets \
  --output-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw \
  --image-size 224 \
  --fov-y-degrees 45 \
  --radius-scale 2.4 \
  --max-objects 5
```

建议参数：

- `--objaverse-root`
- `--output-root`
- `--object-key`
- `--max-objects`
- `--image-size`
- `--fov-y-degrees`
- `--radius-scale`
- `--min-camera-radius`
- `--pyopengl-platform`
- `--overwrite`
- `--skip-existing`

**Failure Handling**

- 单物体失败不应终止整批运行
- 对空 mesh、缺失材质、退化 bbox、不可解析文件做物体级报错记录
- 失败写入 `manifest.json`
- 已生成目录默认跳过，除非显式 `--overwrite`

**Validation**

至少包含三层验证：

1. 单物体冒烟
   - 渲染 1 个物体
   - 检查 8 张 RGB、8 张 depth、8 张 mask 是否齐全
2. 数值契约验证
   - `camera_params.npz` 中每个数组 shape 正确
   - depth 非全 0
   - mask 非全空
3. 小批量验证
   - `--max-objects 5`
   - 确认失败记录和跳过逻辑有效

**Non-Goals**

- 不保证当前 `/mnt/2/projects/Pi3` 直接可消费该格式
- 不为当前 Pi3 代码添加兼容层
- 不把新 multiview 数据写进 `pi3x_raw`
- 不做训练侧联调
