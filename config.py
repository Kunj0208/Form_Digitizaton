import os

# Project configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FORMS_INPUT_DIR = os.path.join(BASE_DIR, 'forms', 'input')
FORMS_PROCESSED_DIR = os.path.join(BASE_DIR, 'forms', 'processed')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')

# Create directories if they don't exist
for directory in [FORMS_INPUT_DIR, FORMS_PROCESSED_DIR, OUTPUT_DIR, TEMPLATES_DIR]:
    os.makedirs(directory, exist_ok=True)

# OCR Configuration
TESSERACT_CONFIG = '--oem 3 --psm 6'
CONFIDENCE_THRESHOLD = 30

# Supported image formats
SUPPORTED_FORMATS = ('.png', '.jpg', '.jpeg', '.tiff', '.bmp')