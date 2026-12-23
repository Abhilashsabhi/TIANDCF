"""Single-pass raw extraction from one ROS 2 bag.

Stores every tracked detection with LiDAR range estimates from the scans
around its camera timestamp, plus GNSS/INS, IMU and front-radar streams.
Lead selection, filtering and resampling happen later in build_scenes.py.
"""
import argparse
import glob
import math
import os
import struct
import sys
import time

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, Imu, PointCloud2
from novatel_oem7_msgs.msg import INSPVA

TOPICS = ['/camera1_images', '/rslidar_points', '/novatel/oem7/inspva',
          '/novatel/oem7/imu/data', '/radar_obj']
TARGET_CLASSES = [1, 2, 3, 5, 7]  # COCO: bicycle, car, motorcycle, bus, truck
DET_CONF = 0.1
# 24 = front ARS long-range radar; 3 = front-left SRR (only forward radar in late Kurnool_IITH bags).
# Objects from all sensors are reported in vehicle coordinates.
RADAR_IDS = (24, 3)
RADAR_FIELDS = {'dist_x': 0, 'dist_y': 1, 'dist_x_std': 6, 'rcs': 18,
                'score': 19, 'vabs_x': 20, 'vabs_y': 21}
SCAN_WINDOW = 0.35   # s, LiDAR scans kept per detection on either side
GROUND_MARGIN = 0.3  # m above estimated ground


class Projector:
    def __init__(self):
        self.K = np.array([[9.134805991393813e+02, 0, 6.637332643346090e+02],
                           [0, 8.292518104360578e+02, 3.716420396871482e+02],
                           [0, 0, 1]])
        roll, pitch, yaw = np.deg2rad([92.9553714, 0.6685504, 91.8039624])
        Rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        self.R = Rx @ Ry @ Rz
        self.T = np.array([-0.250615657638058, -0.184869402854930, -0.446259382396572])

    def project(self, pts, w, h):
        cam = pts @ self.R.T + self.T
        front = cam[:, 2] > 0.5
        cam, lid_z = cam[front], pts[front, 2]
        uvw = cam @ self.K.T
        u = uvw[:, 0] / uvw[:, 2]
        v = uvw[:, 1] / uvw[:, 2]
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return u[ok].astype(np.float32), v[ok].astype(np.float32), cam[ok, 2].astype(np.float32), lid_z[ok].astype(np.float32)


def cloud_xyz(msg):
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)
    xyz = raw[:, :12].copy().view(np.float32).reshape(-1, 3)
    return xyz[np.isfinite(xyz).all(axis=1)]


def ground_height(xyz):
    corridor = (xyz[:, 0] > 3) & (xyz[:, 0] < 30) & (np.abs(xyz[:, 1]) < 4)
    return float(np.percentile(xyz[corridor, 2], 5)) if corridor.sum() > 50 else float('nan')


def nearest_cluster_depth(d, bin_w=0.5, min_frac=0.15, min_pts=3):
    if d.size < min_pts:
        return np.nan, d.size
    d = np.sort(d)
    edges = np.arange(d[0], d[-1] + bin_w, bin_w)
    if edges.size < 2:
        return float(np.median(d)), d.size
    hist, edges = np.histogram(d, bins=edges)
    need = max(min_pts, min_frac * d.size)
    for i, c in enumerate(hist):
        lo, hi = edges[max(i - 1, 0)], edges[min(i + 2, len(edges) - 1)]
        sel = d[(d >= lo) & (d <= hi)]
        if sel.size >= need:
            return float(np.median(sel)), sel.size
    return float(np.median(d)), d.size


def depth_estimates(scan, box):
    u, v, dep, lz, gz = scan
    x1, y1, x2, y2 = box
    full = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
    n_full = int(full.sum())
    d_med = float(np.median(dep[full])) if n_full else np.nan
    bw, bh = x2 - x1, y2 - y1
    inner = (u >= x1 + 0.25 * bw) & (u <= x2 - 0.25 * bw) & (v >= y1 + 0.1 * bh) & (v <= y2 - 0.15 * bh)
    if np.isfinite(gz):
        inner &= lz > gz + GROUND_MARGIN
    d_rob, n_rob = nearest_cluster_depth(dep[inner])
    return n_full, d_med, n_rob, d_rob


def parse_radar(d):
    o = 4
    sec, ns = struct.unpack_from('<iI', d, o); o += 8
    L = struct.unpack_from('<I', d, o)[0]; o += 4 + L; o = (o + 3) // 4 * 4
    sensor = struct.unpack_from('<I', d, o)[0]; o += 4
    fields = []
    for _ in range(32):
        n = struct.unpack_from('<I', d, o)[0]; o += 4
        fields.append(np.frombuffer(d, dtype='<f4', count=n, offset=o)); o += 4 * n
    return sec + ns * 1e-9, sensor, fields


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag_dir')
    ap.add_argument('out_file')
    ap.add_argument('--model', default='yolo26m.pt')
    ap.add_argument('--max_frames', type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    names = model.names
    proj = Projector()

    dbs = glob.glob(os.path.join(args.bag_dir, '*.db3'))
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=dbs[0], storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=TOPICS))

    frames, dets, det_lidar, scans, gnss, imu, radar = [], [], [], [], [], [], []
    scan_cache = {}   # scan_idx -> projected arrays
    pending = []      # detections waiting for scans after their timestamp
    img_wh = None
    n_frames = 0
    t_start = time.time()

    def flush(force=False):
        if not scans:
            return
        newest = scans[-1][0]
        keep = []
        for p in pending:
            t_cam, det_idx, box = p
            if not force and newest < t_cam + SCAN_WINDOW:
                keep.append(p)
                continue
            for si, (t_bag, _, _) in enumerate(scans):
                if abs(t_bag - t_cam) <= SCAN_WINDOW and si in scan_cache:
                    n_full, d_med, n_rob, d_rob = depth_estimates(scan_cache[si], box)
                    det_lidar.append((det_idx, si, t_bag - t_cam, n_full, d_med, n_rob, d_rob))
        pending[:] = keep
        oldest_needed = min([p[0] for p in pending], default=newest) - SCAN_WINDOW - 0.05
        for si in [k for k in scan_cache if scans[k][0] < oldest_needed]:
            del scan_cache[si]

    while reader.has_next():
        topic, data, t = reader.read_next()
        t_bag = t * 1e-9
        if topic == '/novatel/oem7/inspva':
            m = deserialize_message(data, INSPVA)
            gnss.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, t_bag, m.latitude, m.longitude,
                         m.north_velocity, m.east_velocity, m.up_velocity, m.azimuth, m.pitch, m.roll))
        elif topic == '/novatel/oem7/imu/data':
            m = deserialize_message(data, Imu)
            a, w = m.linear_acceleration, m.angular_velocity
            imu.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, t_bag, a.x, a.y, a.z, w.x, w.y, w.z))
        elif topic == '/radar_obj':
            t_hdr, sensor, f = parse_radar(data)
            if sensor in RADAR_IDS:
                for k in range(f[0].size):
                    radar.append((t_hdr, t_bag, sensor, k) + tuple(float(f[i][k]) for i in RADAR_FIELDS.values()))
        elif topic == '/rslidar_points':
            if img_wh is None:
                continue
            m = deserialize_message(data, PointCloud2)
            xyz = cloud_xyz(m)
            gz = ground_height(xyz)
            u, v, dep, lz = proj.project(xyz, *img_wh)
            si = len(scans)
            scans.append((t_bag, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, gz))
            scan_cache[si] = (u, v, dep, lz, gz)
            flush()
        elif topic == '/camera1_images':
            m = deserialize_message(data, Image)
            img = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, 3)
            if m.encoding == 'rgb8':
                img = img[:, :, ::-1]
            img_wh = (m.width, m.height)
            t_cam = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            fi = len(frames)
            frames.append((t_cam, t_bag))
            res = model.track(np.ascontiguousarray(img), persist=True, tracker='bytetrack.yaml', conf=DET_CONF,
                              classes=TARGET_CLASSES, verbose=False)[0]
            b = res.boxes
            if b is not None and len(b):
                xyxy = b.xyxy.cpu().numpy()
                cls = b.cls.cpu().numpy().astype(int)
                conf = b.conf.cpu().numpy()
                ids = b.id.cpu().numpy().astype(int) if b.id is not None else -np.ones(len(cls), int)
                for box, c, p, tid in zip(xyxy, cls, conf, ids):
                    di = len(dets)
                    dets.append((fi, int(tid), int(c), float(p), *map(float, box)))
                    pending.append((t_cam, di, box))
            n_frames += 1
            if args.max_frames and n_frames >= args.max_frames:
                break
    flush(force=True)

    def arr(rows, cols, dtype=np.float64):
        a = np.array(rows, dtype=dtype) if rows else np.zeros((0, len(cols)), dtype)
        return a.reshape(-1, len(cols))

    np.savez_compressed(
        args.out_file,
        frames=arr(frames, ['t_cam', 't_bag']),
        dets=arr(dets, ['frame', 'track', 'cls', 'conf', 'x1', 'y1', 'x2', 'y2']),
        det_lidar=arr(det_lidar, ['det', 'scan', 'dt_bag', 'n_full', 'd_med', 'n_rob', 'd_rob']),
        scans=arr(scans, ['t_bag', 't_hdr', 'ground_z']),
        gnss=arr(gnss, ['t_hdr', 't_bag', 'lat', 'lon', 'vn', 've', 'vu', 'azimuth', 'pitch', 'roll']),
        imu=arr(imu, ['t_hdr', 't_bag', 'ax', 'ay', 'az', 'wx', 'wy', 'wz']),
        radar=arr(radar, ['t_hdr', 't_bag', 'sensor', 'obj'] + list(RADAR_FIELDS)),
        class_names=np.array([names[i] for i in range(len(names))]),
        image_wh=np.array(img_wh if img_wh else (0, 0)),
    )
    print(f'{os.path.basename(args.bag_dir)}: {n_frames} frames, {len(dets)} dets, {len(scans)} scans, '
          f'{len(gnss)} gnss, {len(imu)} imu, {len(radar)} radar objs in {time.time() - t_start:.0f}s', flush=True)


if __name__ == '__main__':
    sys.exit(main())
