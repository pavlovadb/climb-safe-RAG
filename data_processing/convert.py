from pymupdf4llm import to_markdown

markdown_content = to_markdown("/Users/daniela_pavlova/Desktop/ANAC+2024+Digital.pdf")

with open("output.md", "w", encoding="utf-8") as f:
    f.write(markdown_content)