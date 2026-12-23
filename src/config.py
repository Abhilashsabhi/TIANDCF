"""Central path configuration. Override any path with an environment variable; defaults are relative to the repository root.

TIAND_RAW  raw ROS 2 bags:   <TIAND_RAW>/<session>/rosbag2_*/{metadata.yaml, *.db3}
TIAND_OUT  all derived data: raw_extract/, stage1_lead.pkl, scenes_v2.pkl, CF_DATA_v2/, *.pkl results, *.json
TIAND_EXT  optional external datasets for the cross-dataset study: <TIAND_EXT>/<Name>_{train,val,test}.npy
TIAND_FIG  figures written by make_figs*.py
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _p(var, default):
    p = os.environ.get(var, os.path.join(ROOT, default)); return p.rstrip('/') + '/'
RAW = _p('TIAND_RAW', 'data/raw')
R = _p('TIAND_OUT', 'data/processed')
EXT = _p('TIAND_EXT', 'data/external')
FIG = _p('TIAND_FIG', 'figures')
os.makedirs(FIG, exist_ok=True)
