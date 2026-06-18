import glob, json, collections
import pyarrow.parquet as pq

files = sorted(glob.glob("/scratch3/kha053/vamos/vamos_dataset/data/*.parquet"))
res_ct = collections.Counter()         # image resolution
fx_ct  = collections.Counter()         # focal length fx (rounded) - intrinsics fingerprint
ext_ct = collections.Counter()         # T_imu_to_camera height z (extrinsics fingerprint)
combo  = collections.Counter()         # (res, fx, cam_height) signature ~ embodiment
total=0; bad=0
for f in files:
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(columns=["camera_params"], batch_size=4096):
        for cp in batch.to_pydict()["camera_params"]:
            total+=1
            try:
                d=json.loads(cp)
                w=d["resolution"]["width"]; h=d["resolution"]["height"]
                fx=round(d["camera_matrix"]["data"][0],1)
                cz=round(d["T_imu_to_camera"]["data"][11],3)  # camera height in imu frame
                res_ct[(w,h)]+=1; fx_ct[fx]+=1; ext_ct[cz]+=1
                combo[(w,h,fx,cz)]+=1
            except Exception:
                bad+=1
print("total rows:",f"{total:,}","| unparseable:",bad)
print("\n# distinct resolutions:",len(res_ct))
for k,n in res_ct.most_common(): print("  ",k,f"{n:,}")
print("\n# distinct fx (focal px):",len(fx_ct))
for k,n in fx_ct.most_common(12): print("  fx=",k,f"{n:,}")
print("\n# distinct camera mount heights (T_imu_to_camera z):",len(ext_ct))
for k,n in ext_ct.most_common(12): print("  z=",k,f"{n:,}")
print("\n# distinct (res,fx,height) signatures =~ embodiments/sensor rigs:",len(combo))
for k,n in combo.most_common(15): print("  ",k,f"{n:,}")
