import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ingestion.pdf_extractor import PDFExtractor

extractor = PDFExtractor()

pdf = "data/papers/attention.pdf"

print("\n=== TESTING TEXT ===")
text = extractor.extract_text(pdf)
print(f"First 200 chars: {text[:200]}")

print("\n=== TESTING IMAGES ===")
images = extractor.extract_images(pdf, "data/images")
print(f"Total images: {len(images)}")
if images:
    print(f"First image: {images[0]}")

print("\n=== TESTING TABLES ===")
tables = extractor.extract_tables(pdf)
print(f"Total tables: {len(tables)}")
if tables:
    print(f"First table preview:\n{tables[0]['text'][:200]}")