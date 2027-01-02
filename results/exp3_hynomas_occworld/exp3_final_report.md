# EXP3 v2.0 Dual-Track World Models Final Report

Generated: `2027-01-02T07:40:07.844987+00:00`

## Track A: `OccWorld-O` (`Occ3D-nuScenes`, 150 independent val scenes)
- Full 4,219-window Native parity: mIoU `25.47 / 15.14 / 10.57` (published `25.47 / 15.14 / 10.58`)
- `Arm1_Native (BF16, 276.1 MB)`: 3s=`19.99`, 6s=`13.15`, 10s=`9.38`, 10s `bs=32`=`16.83 GB / 36.60 ms/f`
- `Arm2_UnifINT4 (g128, 148.8 MB)`: 3s=`18.99`, 6s=`12.44`, 10s=`8.86`
- `Arm3_Door1_Jpi (154.4 MB)`: 3s=`20.01`, 6s=`13.20`, 10s=`9.40`
- `Arm4_Door12_DDR5 (W_hot=6, 154.4 MB)`: 3s=`20.08`, 6s=`13.35`, 10s=`9.55`, 10s `bs=32`=`13.93 GB / 19.02 ms/f`
- `Arm5_Full (Door 1+2+3)`: `all_pass=True`, `max_diff=0.0`, `mean_rb=0.0187 ms`, `ECC=80/80 healed, 0 err`

## Track B: `Hy-Nomas-8B` (`Hy-Nomas-Bench`)
- Bench-4 (`n=24` cases / `96` round-trip pairs, `480x832`, `8` steps):
  - `official_lowmem_int8`: wt=`8.443 GB`, PSNR=`10.78`, LPIPS=`0.5762`, DINOv2=`0.6947`, CLIP-I=`0.8890`, Orig→Fin Drift=`0.2569`, VRAM=`18.18 GB`
  - `uniform_int4`: wt=`4.791 GB`, PSNR=`16.02`, LPIPS=`0.4432`, DINOv2=`0.6227`, CLIP-I=`0.8845`, Orig→Fin Drift=`0.3974`, VRAM=`18.17 GB`
  - `door1_jpi`: wt=`5.424 GB`, PSNR=`11.17`, LPIPS=`0.5944`, DINOv2=`0.6952`, CLIP-I=`0.8934`, Orig→Fin Drift=`0.2306`, VRAM=`17.50 GB`
  - `door12_ddr5`: wt=`5.424 GB`, PSNR=`11.45`, LPIPS=`0.5770`, DINOv2=`0.7108`, CLIP-I=`0.8962`, Orig→Fin Drift=`0.2299`, VRAM=`17.50 GB`
  - `threedoor_full`: `max_diff=0.0`, `ptr_trunc=1.2939 ms`, `gpu_restore=362.6 ms`, `ECC=16/16`
- Mirror SHA-256 verification: ALL 3 JSONs MATCH BYTE-FOR-BYTE.
