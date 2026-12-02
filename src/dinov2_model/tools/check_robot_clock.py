#!/usr/bin/env python3
"""Read PC/robot clock offset over SSH; never changes clocks or ROS settings."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import time

REMOTE = '''import json,platform,subprocess,sys,time
for line in sys.stdin:
    if line.strip() == "meta":
        try:
            status = subprocess.run(["timedatectl","show","-p","NTPSynchronized","-p","NTP"],capture_output=True,text=True,timeout=3)
            ntp = status.stdout.strip() or status.stderr.strip()
        except (OSError,subprocess.TimeoutExpired):
            ntp = "unavailable"
        print(json.dumps({"host":platform.node(),"ntp":ntp}),flush=True)
    else:
        print(json.dumps({"remote_ns":time.time_ns()}),flush=True)
'''


def offset_sample(before_ns, remote_ns, after_ns):
    return {'robot_minus_pc_ms':(remote_ns-(before_ns+after_ns)/2)/1e6,
            'round_trip_ms':(after_ns-before_ns)/1e6,
            'uncertainty_ms':(after_ns-before_ns)/2e6}


def measure(peer, count=12, *, control_path=None, batch_mode=False):
    ssh_args = ['ssh', '-o', 'ConnectTimeout=5', '-o', 'StrictHostKeyChecking=yes']
    if control_path:
        ssh_args += ['-o', 'ControlPath='+str(control_path)]
    if batch_mode:
        ssh_args += ['-o', 'BatchMode=yes']
    process = subprocess.Popen(ssh_args+[peer, 'python3 -u -c '+shlex.quote(REMOTE)],
                               stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    def exchange(text):
        process.stdin.write(text+'\n');process.stdin.flush()
        line=process.stdout.readline()
        if not line:
            raise RuntimeError('SSH returned no clock data. Check the authentication message in your terminal.')
        return json.loads(line)
    try:
        metadata=exchange('meta')  # Authenticate before the timed exchanges.
        samples=[]
        for _ in range(count):
            before=time.time_ns();response=exchange('time');after=time.time_ns()
            samples.append(offset_sample(before,response['remote_ns'],after))
        best=min(samples,key=lambda x:x['round_trip_ms'])
        return {'checked_at_utc':datetime.now(timezone.utc).isoformat(),'peer':peer,
                'remote':metadata,'best_sample':best,'samples':samples,
                'sign':'Positive offset means robot clock is ahead of PC.',
                'interpretation':'Clock offset is bounded by network round trip, not a camera-latency measurement.',
                'changes_made':False}
    finally:
        process.stdin.close()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot',default='ubuntu@192.168.0.200')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[3]/'log/autorace_tuning/robot_clock_check.json')
    parser.add_argument('--control-path',type=Path,help='Reuse an authenticated SSH socket, e.g. the camera helper connection')
    parser.add_argument('--batch-mode',action='store_true',help='Never prompt for a password')
    args=parser.parse_args()
    print('Read-only SSH clock check; no password prompt.' if args.batch_mode else
          'Read-only SSH clock check. Enter your SSH password only in this terminal if prompted.',flush=True)
    try:
        result=measure(args.robot,control_path=args.control_path,batch_mode=args.batch_mode)
    except (RuntimeError, OSError) as exc:
        parser.exit(1, str(exc)+'\n')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));print('Saved: '+str(args.output))


if __name__=='__main__':main()
