# Ponto de entrada da função Python do Vercel. Expõe a mesma aplicação FastAPI usada localmente.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi_angola_backend import app  # noqa: E402,F401
