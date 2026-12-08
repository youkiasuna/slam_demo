# 用法：.pixi/envs/default/bin/python tools/tags/dump_tag_frames.py <run>  → <run>/tag_frames.npz（有偵測到貼紙的畫面每兩張取一張，給 depth_eval.py）
import sys, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
run=sys.argv[1]; det=np.load(run+'/tags_det.npz')['det']
keep=set(sorted({round(t,4) for t in det[:,0]})[::2])
r=rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=run+'/bag',storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
r.set_filter(rosbag2_py.StorageFilter(topics=['/camera/image_raw']))
T=[];I=[]
while r.has_next():
    _,d,ts=r.read_next();s=round(ts/1e9,4)
    if s not in keep: continue
    m=deserialize_message(d,Image);img=np.frombuffer(m.data,np.uint8).reshape(m.height,m.width,-1)[:,:,:3]
    I.append(img if m.encoding.lower().startswith('rgb') else img[:,:,::-1]);T.append(s)
np.savez(run+'/tag_frames.npz',t=np.array(T),rgb=np.stack(I));print(len(T))
