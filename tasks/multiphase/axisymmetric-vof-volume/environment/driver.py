"""Run the submitted module through the unchanged public caller."""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("submission", sys.argv[1])
submission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)

print(
    json.dumps(
        [submission.volume(c["cells"]) for c in json.load(sys.stdin)], allow_nan=False
    )
)
