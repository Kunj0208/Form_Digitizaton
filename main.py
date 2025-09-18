#!/usr/bin/env python3
import os
import sys
import pytesseract

# Add this line for Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

from form_processor import EnhancedFormProcessor  # This will work now
from config import *


def main():
    print("=" * 60)
    print("ENHANCED FORM DIGITIZATION TOOL")
    print("=" * 60)

    processor = EnhancedFormProcessor(debug=True)

    image_files = [f for f in os.listdir(FORMS_INPUT_DIR)
                   if f.lower().endswith(SUPPORTED_FORMATS)]

    if not image_files:
        print(f"No images found in: {FORMS_INPUT_DIR}")
        return

    print(f"Found {len(image_files)} image(s) to process")

    df = processor.process_all_forms_enhanced()

    if not df.empty:
        processor.save_to_csv_enhanced(df)
        print("✅ Processing completed!")
    else:
        print("⚠️ No data extracted")


if __name__ == "__main__":
    main()