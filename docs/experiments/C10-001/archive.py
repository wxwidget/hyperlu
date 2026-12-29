"""Archive workflow outputs with portable paths. No binaries, keys or licenses."""
import json
from pathlib import Path
import sys

dest = Path(__file__).resolve().parent
for name in sys.argv[2:] or ("full", "panel10", "panel100", "ablation", "cold-test"):
    if name not in ("full", "panel10", "panel100", "ablation", "cold-test"):
        raise ValueError(name)
    src = Path(sys.argv[1]) / name
    assert (src / "comparisons.csv").exists()
    out = dest / name
    out.mkdir(exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    for key in ("driver", "reference_driver", "out", "cktso_lib"):
        if cfg[key]:
            cfg[key] = Path(cfg[key]).name
    cfg["cktso_cwd"] = None
    cfg["lists"] = [Path(p).name for p in cfg["lists"]]
    (out / "config.json").write_text(json.dumps(cfg, indent=2)+"\n")
    for file in ("runs.csv", "steps.csv", "stderr.log"):
        (out / file).write_text((src / file).read_text().rstrip()+"\n")
