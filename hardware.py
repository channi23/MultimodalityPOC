"""Capture non-identifying setup details and one optional throughput probe."""

import argparse, json, platform, subprocess, time
import requests


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def hardware(probe=False):
    info = {"os": platform.system(), "architecture": platform.machine()}
    if platform.system() == "Darwin":
        data = json.loads(
            command(
                "system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"
            )
        )
        hw = data["SPHardwareDataType"][0]
        info.update(
            cpu=hw.get("chip_type"),
            cores=hw.get("number_processors"),
            ram=hw.get("physical_memory"),
            gpu=[x.get("sppci_model") for x in data["SPDisplaysDataType"]],
            vram="unified" if platform.machine() == "arm64" else None,
        )
    elif platform.system() == "Linux":
        with open("/proc/cpuinfo") as f:
            info["cpu"] = next(
                (
                    line.split(":")[-1].strip()
                    for line in f
                    if line.startswith("model name")
                ),
                platform.machine(),
            )
        with open("/proc/meminfo") as f:
            info["ram"] = f.readline().split(":")[-1].strip()
        try:
            info["nvidia_gpu_vram"] = command(
                "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            info["nvidia_gpu_vram"] = None
    if probe:
        start = time.perf_counter()
        r = requests.get(
            "https://speed.cloudflare.com/__down?bytes=10000000", timeout=60
        )
        r.raise_for_status()
        sec = time.perf_counter() - start
        if len(r.content) != 10000000:
            raise ValueError("Unexpected probe size")
        info.update(
            cloudflare_bytes=len(r.content),
            seconds=sec,
            download_mbps=round(80 / sec, 2),
        )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    print(json.dumps(hardware(parser.parse_args().probe), indent=2))
