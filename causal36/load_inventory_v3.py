"""Export Grid2Op load metadata and a user-editable critical-load template."""
from pathlib import Path

from .common import create_env, reset_env, validate_grid
from .risk_v3 import export_load_inventory


def inspect_loads_v3(outdir: Path, env_name: str):
    env = create_env(env_name)
    try:
        validate_grid(env, 36, 59)
        obs = reset_env(env, 2027)
        inventory, critical = export_load_inventory(env, obs, Path(outdir))
        print(f"[v3-loads] inventory: {inventory.resolve()}", flush=True)
        print(f"[v3-loads] critical-load template: {critical.resolve()}", flush=True)
        print("[v3-loads] Grid2Op does not label hospitals/critical customers; edit critical_loads.csv manually.", flush=True)
        return {"load_inventory": str(inventory), "critical_loads_template": str(critical)}
    finally:
        env.close()
