import sys, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
bag=sys.argv[1]
r=rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag,storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
types={t.name:t.type for t in r.get_all_topics_and_types()}
want=['/camera/image_raw','/imu/data','/slam/odom','/floor_ekf/odom','/cmd_vel_nav','/cmd_vel_safe','/cmd_vel','/cmd_vel_teleop','/map','/local_costmap/costmap','/plan','/vio_guard/state']
r.set_filter(rosbag2_py.StorageFilter(topics=want))
logt={k:[] for k in want}; lat={k:[] for k in want}
cls={k:get_message(types[k]) for k in want if k in types}
while r.has_next():
    tp,data,t=r.read_next()
    logt[tp].append(t*1e-9)
    if tp in ('/camera/image_raw','/imu/data','/slam/odom','/floor_ekf/odom','/map','/local_costmap/costmap'):
        m=deserialize_message(data,cls[tp]); s=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        lat[tp].append(t*1e-9-s)
for k in want:
    a=np.array(logt[k])
    if len(a)<3: print(k,len(a)); continue
    dt=np.diff(a); dtm=np.median(dt)
    s=f'{k}: n={len(a)} median_dt={dtm*1000:.1f}ms ({1/dtm:.1f}Hz)'
    if lat[k]:
        l=np.array(lat[k])*1000; s+=f' latency(log-stamp) median={np.median(l):.1f}ms p90={np.percentile(l,90):.1f}ms'
    print(s)
def chain(a,b):
    A=np.array(logt[a]);B=np.array(logt[b]); 
    if len(A)==0 or len(B)==0: return
    i=np.searchsorted(A,B)-1; ok=i>=0; g=(B[ok]-A[i[ok]])*1000; g=g[g<500]
    print(f'{a} -> {b}: n={len(g)} median gap={np.median(g):.1f}ms p90={np.percentile(g,90):.1f}ms')
chain('/cmd_vel_nav','/cmd_vel_safe'); chain('/cmd_vel_safe','/cmd_vel'); chain('/cmd_vel_teleop','/cmd_vel')
