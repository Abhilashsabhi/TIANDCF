"""Blind lead audit: new random frames, all detections lettered left-to-right, the pipeline's choice hidden (kept in the key)."""
import config
import sys, os, glob, pickle, collections, csv, json, numpy as np, cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from lead import in_roi, W, H
R = config.R; RAW = config.RAW
OUT = 'audit_blind/'; os.makedirs(OUT + 'img', exist_ok=True); N = {'Bangalore_Kurnool': 28, 'Kurnool_IITH': 22, 'salem': 20, 'Dindigul': 10}
CLS = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}; LET = 'ABCDEFGHIJKL'
S = pickle.load(open(R + 'scenes_v2.pkl', 'rb')); rng = np.random.RandomState(11); picks = []
for city, n in N.items():
    cs = [c for c in S if c['city'] == city]
    for _ in range(n):
        c = cs[rng.randint(len(cs))]; t = c['t']; k = rng.randint(len(t) // 8, len(t) - len(t) // 8); picks.append((city, c['bag'], c['id'], float(t[k])))
rng.shuffle(picks); byb = collections.defaultdict(list)
for i, p in enumerate(picks): byb[(p[0], p[1])].append(i)
rows = [None] * len(picks); letters = {}
for (city, bag), idxs in byb.items():
    z = np.load(f'{R}raw_extract/{city}/{bag}.npz'); fr, dets = z['frames'], z['dets']; off = np.median(fr[:, 1] - fr[:, 0]); tcam = fr[:, 0] + off
    want = {}
    for i in idxs: want[int(np.argmin(np.abs(tcam - picks[i][3])))] = i
    reader = rosbag2_py.SequentialReader(); dbs = glob.glob(f'{RAW}{city}/{bag}/*.db3')
    reader.open(rosbag2_py.StorageOptions(uri=dbs[0], storage_id='sqlite3'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/camera1_images'])); fi = -1; mx = max(want)
    while reader.has_next() and fi < mx:
        _, data, _ = reader.read_next(); fi += 1
        if fi not in want: continue
        i = want[fi]; msg = deserialize_message(data, Image); img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding.startswith('rgb'): img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img = np.ascontiguousarray(img[:, :, :3]); d = dets[dets[:, 0] == fi]; d = d[np.isin(d[:, 2], list(CLS))]
        ok = np.isin(d[:, 2], [2, 5, 7]) & in_roi(d[:, 4], d[:, 7], d[:, 6]); lead = -1
        if ok.any(): c = np.where(ok)[0]; lead = c[np.argmax(d[c, 6] - d[c, 4])]
        order = np.argsort((d[:, 4] + d[:, 6]) / 2)[:len(LET)]; let = {}
        for L_, j in zip(LET, order):
            x1, y1, x2, y2 = [int(v) for v in d[j, 4:8]]; let[j] = L_
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), 2); cv2.rectangle(img, (x1, y1 - 20), (x1 + 22, y1), (0, 165, 255), -1)
            cv2.putText(img, L_, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.imwrite(f'{OUT}img/{i+1:02d}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85]); letters[i + 1] = [LET[k] for k in range(len(order))]
        rows[i] = (i + 1, city, bag, picks[i][2], fi, let.get(lead, 'NONE' if lead < 0 else 'HIDDEN'), len(order))
    print(city, bag, 'done', flush=True)
with open(OUT + 'blind_key.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'session', 'bag', 'scene_id', 'frame', 'pipeline_letter', 'n_boxes']); w.writerows(rows)
json.dump(letters, open(OUT + 'letters.json', 'w')); print('rows', sum(r is not None for r in rows))
