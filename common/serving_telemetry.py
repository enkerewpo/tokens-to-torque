"""Bounded, one-second GPU temperature and utilization sampling."""
import argparse, csv, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--output',required=True)
p.add_argument('--seconds',type=int,default=900)
a=p.parse_args(); start=time.monotonic()
with Path(a.output).open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['elapsed_s','temperature_c','utilization_pct','power_w'])
 while time.monotonic()-start<a.seconds:
  r=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,power.draw',
      '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
  w.writerow([round(time.monotonic()-start,3),*r.stdout.strip().split(', ')]); f.flush()
  time.sleep(1)
