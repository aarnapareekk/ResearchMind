import fitz
import os
import pdfplumber


class PDFExtractor:
    """
    Multimodal PDF Extractor for ResearchMind.

    Extracts:
    1. Text   -> for semantic search
    2. Images -> for figure understanding
    3. Tables -> for structured data

    Each with metadata (paper name, page number)
    so retrieval knows WHERE each piece came from.
    """

    # ---------- TEXT ----------

    def extract_text(self, pdf_path):
        """Extract full text from PDF"""

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        doc = fitz.open(pdf_path)
        text = ""

        for page in doc:
            text += page.get_text()

        doc.close()

        print(f"   Text extracted ({len(text)} chars)")
        return text

    # ---------- IMAGES ----------

    def extract_images(self, pdf_path, output_folder):
        """
        Extract images with metadata.

        WHY metadata matters:
        - We track which paper + page each image is from
        - Skip tiny decorative images (< 5KB)

        Returns:
            list[dict] with image info
        """

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        paper_name = os.path.splitext(
            os.path.basename(pdf_path)
        )[0]

        # Paper-specific folder
        paper_folder = os.path.join(
            output_folder,
            paper_name
        )
        os.makedirs(paper_folder, exist_ok=True)

        doc = fitz.open(pdf_path)
        image_records = []
        image_count = 0

        for page_num in range(len(doc)):
            page = doc[page_num]
            images = page.get_images(full=True)

            for img_index, img in enumerate(images):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    ext = base_image["ext"]

                    # Skip tiny images (icons, bullets)
                    if len(image_bytes) < 5000:
                        continue

                    image_count += 1
                    image_name = (
                        f"{paper_name}_"
                        f"page{page_num + 1}_"
                        f"fig{image_count}.{ext}"
                    )

                    image_path = os.path.join(
                        paper_folder,
                        image_name
                    )

                    with open(image_path, "wb") as f:
                        f.write(image_bytes)

                    image_records.append({
                        "paper": paper_name,
                        "page": page_num + 1,
                        "figure_id": image_count,
                        "filename": image_name,
                        "path": image_path,
                        "size_bytes": len(image_bytes)
                    })

                except Exception as e:
                    print(f"   Image error: {e}")
                    continue

        doc.close()

        print(f"   Images extracted: {len(image_records)}")
        return image_records

    # ---------- TABLES ----------

    def extract_tables(self, pdf_path):
        """
        Extract tables using pdfplumber.

        WHY pdfplumber:
        - Detects table borders better than PyMuPDF
        - Returns structured rows/columns

        Returns:
            list[dict] with table info
        """

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        paper_name = os.path.splitext(
            os.path.basename(pdf_path)
        )[0]

        table_records = []
        table_count = 0

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    tables = page.extract_tables()

                    for table in tables:
                        if not table:
                            continue

                        # Clean None cells
                        cleaned = []
                        for row in table:
                            cleaned_row = [
                                cell if cell else ""
                                for cell in row
                            ]
                            cleaned.append(cleaned_row)

                        # Convert to text for embedding
                        table_text = self._table_to_text(
                            cleaned
                        )

                        # Skip tiny tables
                        if len(table_text.strip()) < 20:
                            continue

                        table_count += 1

                        table_records.append({
                            "paper": paper_name,
                            "page": page_num + 1,
                            "table_id": table_count,
                            "text": table_text,
                            "rows": len(cleaned),
                            "cols": len(cleaned[0]) if cleaned else 0
                        })

        except Exception as e:
            print(f"   Table error: {e}")

        print(f"   Tables extracted: {table_count}")
        return table_records

    def _table_to_text(self, table):
        """
        Convert table rows to readable text.

        Example:
        [["Model","BLEU"],["BERT","92"]]
        ->
        "Model | BLEU
         BERT  | 92"
        """
        lines = []
        for row in table:
            line = " | ".join(str(cell) for cell in row)
            lines.append(line)
        return "\n".join(lines)