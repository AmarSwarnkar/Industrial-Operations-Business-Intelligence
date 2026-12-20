import json
import os
import base64

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NOTEBOOK_PATH = os.path.join(
    BASE_DIR,
    "Integrated Retail Analytics for Store Optimization.ipynb"
)

OUTPUT_PATH = os.path.join(BASE_DIR, "notebook_export.md")

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    notebook = json.load(f)

with open(OUTPUT_PATH, "w", encoding="utf-8") as output:

    output.write("# Integrated Retail Analytics for Store Optimization\n\n")

    for i, cell in enumerate(notebook["cells"], 1):

        source = "".join(cell.get("source", []))

        if cell["cell_type"] == "markdown":
            output.write(f"\n{source}\n\n")

        elif cell["cell_type"] == "code":
            output.write(f"\n## Code Cell {i}\n\n")
            output.write("```python\n")
            output.write(source)
            output.write("\n```\n\n")

            for result in cell.get("outputs", []):

                output_type = result.get("output_type")

                if output_type == "stream":
                    output.write("### Output\n\n```text\n")
                    output.write("".join(result.get("text", [])))
                    output.write("\n```\n\n")

                elif output_type == "execute_result":
                    data = result.get("data", {})
                    text_data = data.get("text/plain", [])
                    output.write("### Execution Result\n\n```text\n")
                    output.write("".join(text_data) if isinstance(text_data, list) else str(text_data))
                    output.write("\n```\n\n")

                elif output_type == "error":
                    output.write("### Execution Error\n\n```text\n")
                    output.write(result.get("ename", "") + ": ")
                    output.write(result.get("evalue", ""))
                    output.write("\n```\n\n")

                elif output_type == "display_data":
                    data = result.get("data", {})

                    if "image/png" in data:
                        output.write("### Image output (PNG)\n\n")
                        output.write("[Image output is embedded in the original notebook.]\n\n")

    output.write("\n---\nNotebook export completed.\n")

print("Export completed successfully!")
print("Output:", OUTPUT_PATH)
print("Total cells:", len(notebook["cells"]))
