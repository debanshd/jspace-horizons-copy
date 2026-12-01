"""Experiment 7's pods (RULE7.md, README's standing instruction): one network volume, a GPU pod and a CPU pod that mount it.

    python jpp_wsp/wsp7/pods7.py volume --dc EU-NL-1 --size 80     # once; prints the volume id
    python jpp_wsp/wsp7/pods7.py gpu --volume <id> --dc EU-NL-1 --state <file>
    python jpp_wsp/wsp7/pods7.py cpu --volume <id> --dc EU-NL-1 --state <file>
    python jpp_wsp/wsp7/pods7.py terminate --state <file>

A state file holds the pod id and its Jupyter token (never committed), as pod.py's does, so pod.Jupyter drives either pod.
"""

import argparse
import json
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pod import IMAGE, gql  # noqa: E402

GPUS = ["NVIDIA L40S", "NVIDIA A40", "NVIDIA RTX A6000"]  # 48 GB cards; EU-NL-1 has L40S
CPU_INSTANCE = "cpu3g-16-64"  # 16 vCPUs, 64 GB: the 50% model in bfloat16 for the server, and the writer's tensors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["volume", "gpu", "cpu", "terminate"])
    ap.add_argument("--dc", default="EU-NL-1")  # has network volumes, CPU pods and L40S; CA-MTL-1 had no CPU pods free
    ap.add_argument("--size", type=int, default=80)
    ap.add_argument("--volume")
    ap.add_argument("--state", type=Path)
    args = ap.parse_args()

    if args.cmd == "volume":
        q = "mutation($i: CreateNetworkVolumeInput!) { createNetworkVolume(input: $i) { id name size dataCenterId } }"
        print(json.dumps(gql(q, {"i": {"name": "jspace-wsp7", "size": args.size, "dataCenterId": args.dc}})["createNetworkVolume"]))
        return
    if args.cmd == "terminate":
        st = json.loads(args.state.read_text())
        gql("mutation($p: String!) { podTerminate(input: {podId: $p}) }", {"p": st["pod"]})
        print("terminated", st["pod"])
        return

    token = secrets.token_urlsafe(24)
    common = {
        "cloudType": "SECURE", "containerDiskInGb": 30, "imageName": IMAGE, "ports": "8888/http", "volumeMountPath": "/workspace",
        "networkVolumeId": args.volume, "dataCenterId": args.dc, "env": [{"key": "JUPYTER_PASSWORD", "value": token}],
    }  # fmt: skip
    if args.volume in (None, "none"):  # no CPU pod could mount the volume: everything on a larger container disk instead
        common = {k: v for k, v in common.items() if k not in ("networkVolumeId", "volumeMountPath")} | {"containerDiskInGb": 60}
    if args.cmd == "gpu":
        q = "mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i) { id costPerHr machine { gpuDisplayName } } }"
        last = None
        for g in GPUS:
            try:
                pod = gql(q, {"i": common | {"name": "jspace-wsp7-gpu", "gpuTypeId": g, "gpuCount": 1}})["podFindAndDeployOnDemand"]
                break
            except SystemExit as e:  # no machine of this type free in the data center
                last = e
        else:
            raise SystemExit(f"no GPU free in {args.dc}: {last}")
    else:
        q = "mutation($i: deployCpuPodInput!) { deployCpuPod(input: $i) { id costPerHr } }"
        pod = gql(q, {"i": common | {"name": "jspace-wsp7-cpu", "instanceId": CPU_INSTANCE}})["deployCpuPod"]
    args.state.write_text(json.dumps({"pod": pod["id"], "token": token}))
    print(json.dumps(pod))


if __name__ == "__main__":
    main()
