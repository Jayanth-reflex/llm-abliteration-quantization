import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent


def test_standalone_scripts(tiny_gpt2, tmp_path):
    """Run abliteration/*.py in order, with the model name swapped for a tiny local one."""
    for script in ["data_collection", "compute_direction", "inference_intervention", "orthogonalize_weights"]:
        code = (REPO / "abliteration" / f"{script}.py").read_text()
        assert "'gpt2'" in code or '"gpt2"' in code
        code = code.replace("'gpt2'", repr(tiny_gpt2)).replace('"gpt2"', repr(tiny_gpt2))
        subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
