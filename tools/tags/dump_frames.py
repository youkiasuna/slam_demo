# 用法：.pixi/envs/default/bin/python tools/tags/dump_frames.py <run> <Hz>  → <run>/frames5_t.npy、frames5_rgb.npy（給 depth_all.py）
import sys, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
run=sys.argv[1]; hz=float(sys.argv[2])
r=rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=run+'/bag',storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
r.set_filter(rosbag2_py.StorageFilter(topics=['/camera/image_raw']))
T=[];I=[];last=-1e9
while r.has_next():
    _,d,ts=r.read_next();s=ts/1e9
    if s-last<1/hz-0.01: continue
    last=s
    m=deserialize_message(d,Image);img=np.frombuffer(m.data,np.uint8).reshape(m.height,m.width,-1)[:,:,:3]
    I.append(img if m.encoding.lower().startswith('rgb') else img[:,:,::-1]);T.append(s)
np.save(run+'/frames5_t.npy',np.array(T));np.save(run+'/frames5_rgb.npy',np.stack(I));print(len(T))
