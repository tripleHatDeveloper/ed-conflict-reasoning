"""Parameters of the synthetic world. If the environment variable ED_PARAMS points to a JSON file, its values replace the defaults of the simulator."""
import json, os
P = json.load(open(os.environ["ED_PARAMS"], encoding="utf-8")) if os.environ.get("ED_PARAMS") else {}
