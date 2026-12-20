import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NOTEBOOK = os.path.join(
    BASE_DIR,
    "Integrated Retail Analytics for Store Optimization.ipynb"
)

OUTPUT = os.path.join(BASE_DIR, "notebook_code.txt")

with open(NOTEBOOK, encoding="utf-8") as f:
    nb = json.load(f)

with open(OUTPUT, "w", encoding="utf-8") as out:

    for i, cell in enumerate(nb["cells"], 1):

        source = "".join(cell.get("source", []))

        if cell["cell_type"] == "markdown":
            out.write(f"\n{'='*80}\n")
            out.write(f"MARKDOWN CELL {i}\n")
            out.write(f"{'='*80}\n")
            out.write(source + "\n")

        elif cell["cell_type"] == "code":
            out.write(f"\n{'='*80}\n")
            out.write(f"CODE CELL {i}\n")
            out.write(f"{'='*80}\n")
            out.write(source + "\n")

            for result in cell.get("outputs", []):

                if result["output_type"] == "stream":
                    out.write("\n--- OUTPUT ---\n")
                    out.write("".join(result.get("text", [])))

                elif result["output_type"] == "error":
                    out.write("\n--- ERROR ---\n")
                    out.write(result.get("ename", ""))
                    out.write(": ")
                    out.write(result.get("evalue", ""))

                elif result["output_type"] == "execute_result":
                    data = result.get("data", {})
                    text = data.get("text/plain", [])
                    out.write("\n--- RESULT ---\n")
                    out.write(
                        "".join(text) if isinstance(text, list)
                        else str(text)
                    )

print("Export complete:", OUTPUT)
print("Total cells:", len(nb["cells"]))