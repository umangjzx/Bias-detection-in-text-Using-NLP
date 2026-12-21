import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["BIAS_MODEL"] = os.path.join(tempfile.mkdtemp(), "m.joblib")  # never write into the repo
for k in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
    os.environ.pop(k, None)
