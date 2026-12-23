"""Write the bundle's JSON Schemas. A test fails if they drift from the code."""

import json
from pathlib import Path

from distillery.bundle import schemas

out = Path(__file__).parents[1] / "schemas"
out.mkdir(exist_ok=True)
for name, schema in schemas().items():
    (out / name).write_text(json.dumps(schema, indent=2) + "\n")
    print(out / name)
