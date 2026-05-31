# 使用grasp数据的key去下载对应的objaverse物体mesh
python /mnt/2/data/dataset/ForeHOI/download_objaverse_object.py \
    --shard-dir /mnt/2/data/dataset/ForeHOI/graspxl_renders/large_04d5e5e573584fa7831e97ce04e146f4_9 \
    --out-dir /mnt/2/data/dataset/ForeHOI/objaverse_assets

# 下载forehoi数据
python download_forehoi_minimal.py

python /mnt/2/data/dataset/ForeHOI/preprocess/export_forehoi_textured_rrd.py \
    --shard-dir /mnt/2/data/dataset/ForeHOI/graspxl_renders/large_04d5e5e573584fa7831e97ce04e146f4_9 \
    --objaverse-asset /mnt/2/data/dataset/ForeHOI/objaverse_assets/04d5e5e573584fa7831e97ce04e146f4.glb \
    --out outputs/forehoi_left_textured.rrd \
    --max-frames 64 \
    --handedness right

