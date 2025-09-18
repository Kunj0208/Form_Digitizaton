import cv2
import pytesseract
import easyocr
import pandas as pd
import numpy as np
from PIL import Image, ImageEnhance
import re
import os
import json
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from config import *


@dataclass
class TextDetection:
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    method: str
    area: float = 0

    def __post_init__(self):
        self.area = self.bbox[2] * self.bbox[3]


class EnhancedFormProcessor:
    def __init__(self, debug=True):
        self.easyocr_reader = easyocr.Reader(['en'])
        self.debug = debug
        self.setup_logging()

        # Enhanced field patterns for better matching
        self.field_patterns = {
            'proposed_insured_name': [
                r'proposed\s+insured[\'s]*\s+name',
                r'name\s*of\s*proposed\s*insured',
                r'applicant\s*name',
                r'insured\s*name'
            ],
            'birth_date': [
                r'birth\s+date',
                r'date\s+of\s+birth',
                r'dob',
                r'born'
            ],
            'address': [
                r'\baddress\b',
                r'residential\s*address',
                r'home\s*address',
                r'mailing\s*address'
            ],
            'phone_number': [
                r'phone\s*number',
                r'contact\s*number',
                r'mobile\s*number',
                r'telephone'
            ],
            'email_address': [
                r'email\s*address',
                r'e-mail\s*address',
                r'email'
            ],
            'id_number': [
                r'id\s*number',
                r'identification\s*number',
                r'social\s*security\s*number',
                r'ssn'
            ],
            'status': [
                r'status',
                r'marital\s*status'
            ],
            'occupation': [
                r'occupation',
                r'job\s*title',
                r'profession'
            ],
            'annual_premium': [
                r'annual\s*premium',
                r'yearly\s*premium',
                r'premium\s*amount'
            ],
            'planned_modal_premium': [
                r'planned\s*modal\s*premium',
                r'modal\s*premium'
            ],
            'payment_mode': [
                r'payment\s*mode',
                r'payment\s*frequency'
            ],
            'signature': [
                r'signature',
                r'sign\s*here',
                r'applicant\s*signature'
            ],
            'date_signed': [
                r'date',
                r'signed\s*date',
                r'signature\s*date'
            ]
        }

    def setup_logging(self):
        """Setup logging for debugging"""
        logging.basicConfig(level=logging.INFO if self.debug else logging.WARNING)
        self.logger = logging.getLogger(__name__)

    def enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """
        Advanced image enhancement for better OCR results
        """
        # Convert to PIL for enhancement
        pil_image = Image.fromarray(image)

        # Enhance contrast
        enhancer = ImageEnhance.Contrast(pil_image)
        enhanced = enhancer.enhance(1.5)

        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(enhanced)
        enhanced = enhancer.enhance(2.0)

        # Convert back to opencv
        enhanced_cv = np.array(enhanced)

        return enhanced_cv

    def preprocess_image_advanced(self, image_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advanced preprocessing with multiple versions for different OCR needs
        """
        # Read image
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError(f"Could not read image: {image_path}")

        # Create grayscale version
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

        # Version 1: For printed text (high contrast)
        # Apply bilateral filter to reduce noise while preserving edges
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)

        # Adaptive threshold for better text extraction
        adaptive_thresh = cv2.adaptiveThreshold(
            bilateral, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        # Version 2: For handwritten text (softer processing)
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # OTSU threshold
        _, otsu_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological operations to connect broken characters
        kernel = np.ones((2, 2), np.uint8)
        morphed = cv2.morphologyEx(otsu_thresh, cv2.MORPH_CLOSE, kernel)

        return adaptive_thresh, morphed

    def extract_text_with_regions(self, image: np.ndarray, method='tesseract') -> List[TextDetection]:
        """
        Extract text with improved region detection
        """
        detections = []

        if method == 'tesseract':
            # Use different PSM modes for better detection
            configs = [
                '--oem 3 --psm 6',  # Uniform block of text
                '--oem 3 --psm 8',  # Single word
                '--oem 3 --psm 7',  # Single text line
                '--oem 3 --psm 11'  # Sparse text
            ]

            best_results = []
            for config in configs:
                try:
                    data = pytesseract.image_to_data(
                        image, config=config, output_type=pytesseract.Output.DICT
                    )

                    for i in range(len(data['level'])):
                        confidence = int(data['conf'][i])
                        if confidence > 20:  # Lower threshold for better recall
                            text = data['text'][i].strip()
                            if len(text) > 0:
                                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                                detection = TextDetection(
                                    text=text,
                                    confidence=confidence,
                                    bbox=(x, y, w, h),
                                    method=f'tesseract_{config.split()[-1]}'
                                )
                                best_results.append(detection)
                except Exception as e:
                    self.logger.warning(f"Tesseract config {config} failed: {e}")

            detections.extend(best_results)

        elif method == 'easyocr':
            try:
                results = self.easyocr_reader.readtext(
                    image,
                    width_ths=0.7,
                    height_ths=0.7,
                    paragraph=False,
                    detail=1
                )

                for (bbox, text, confidence) in results:
                    if confidence > 0.2:  # Lower threshold
                        # Calculate bounding box
                        x_coords = [point[0] for point in bbox]
                        y_coords = [point[1] for point in bbox]
                        x = int(min(x_coords))
                        y = int(min(y_coords))
                        w = int(max(x_coords) - min(x_coords))
                        h = int(max(y_coords) - min(y_coords))

                        detection = TextDetection(
                            text=text.strip(),
                            confidence=confidence * 100,
                            bbox=(x, y, w, h),
                            method='easyocr'
                        )
                        detections.append(detection)
            except Exception as e:
                self.logger.error(f"EasyOCR failed: {e}")

        return detections

    def merge_and_deduplicate_detections(self, detections: List[TextDetection]) -> List[TextDetection]:
        """
        Merge overlapping detections and remove duplicates
        """
        if not detections:
            return []

        # Sort by area (larger first) to prioritize better detections
        sorted_detections = sorted(detections, key=lambda x: x.area, reverse=True)
        merged = []

        for current in sorted_detections:
            is_duplicate = False

            for existing in merged:
                # Check overlap
                overlap_ratio = self.calculate_bbox_overlap(current.bbox, existing.bbox)
                text_similarity = self.calculate_text_similarity(current.text, existing.text)

                if overlap_ratio > 0.3 or (text_similarity > 0.8 and overlap_ratio > 0.1):
                    # Keep the one with higher confidence or better method
                    if current.confidence > existing.confidence:
                        merged.remove(existing)
                        merged.append(current)
                    is_duplicate = True
                    break

            if not is_duplicate:
                merged.append(current)

        return merged

    def calculate_bbox_overlap(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate overlap ratio between two bounding boxes"""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Calculate intersection
        left = max(x1, x2)
        top = max(y1, y2)
        right = min(x1 + w1, x2 + w2)
        bottom = min(y1 + h1, y2 + h2)

        if left < right and top < bottom:
            intersection = (right - left) * (bottom - top)
            area1 = w1 * h1
            area2 = w2 * h2
            union = area1 + area2 - intersection
            return intersection / union if union > 0 else 0

        return 0

    def calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two text strings"""
        from difflib import SequenceMatcher
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def extract_structured_data(self, detections: List[TextDetection]) -> Dict[str, str]:
        """
        Extract structured data using spatial relationships and field patterns
        """
        form_data = {}

        # Sort detections by position (top to bottom, left to right)
        sorted_detections = sorted(detections, key=lambda x: (x.bbox[1], x.bbox[0]))

        # Create a map of field labels to their positions
        field_positions = {}

        # First pass: identify field labels
        for i, detection in enumerate(sorted_detections):
            text_lower = detection.text.lower().strip()

            for field_name, patterns in self.field_patterns.items():
                for pattern in patterns:
                    if re.search(pattern, text_lower, re.IGNORECASE):
                        field_positions[field_name] = {
                            'index': i,
                            'detection': detection,
                            'value': None
                        }
                        break

        self.logger.info(f"Found field labels: {list(field_positions.keys())}")

        # Second pass: find values for each field
        for field_name, field_info in field_positions.items():
            label_detection = field_info['detection']
            value = self.find_field_value_advanced(sorted_detections, field_info['index'], label_detection)

            if value:
                form_data[field_name] = value
                self.logger.info(f"Found {field_name}: {value}")

        # Special handling for specific fields based on your form
        form_data = self.post_process_extracted_data(form_data, sorted_detections)

        return form_data

    def find_field_value_advanced(self, detections: List[TextDetection], label_index: int,
                                  label_detection: TextDetection) -> Optional[str]:
        """
        Advanced field value detection using spatial relationships
        """
        label_x, label_y, label_w, label_h = label_detection.bbox
        label_right = label_x + label_w
        label_bottom = label_y + label_h

        candidates = []

        # Look for values in nearby positions
        for i, detection in enumerate(detections):
            if i == label_index:
                continue

            det_x, det_y, det_w, det_h = detection.bbox
            text = detection.text.strip()

            # Skip very short or empty text
            if len(text) < 1:
                continue

            # Skip if it looks like another field label
            if any(re.search(pattern, text.lower()) for patterns in self.field_patterns.values() for pattern in
                   patterns):
                continue

            # Calculate spatial relationship
            horizontal_distance = det_x - label_right
            vertical_distance = abs(det_y - label_y)

            # Check if it's in a reasonable position relative to the label
            if (-50 < horizontal_distance < 300) and vertical_distance < 50:
                # Same line or very close
                candidates.append({
                    'text': text,
                    'confidence': detection.confidence,
                    'distance': abs(horizontal_distance) + vertical_distance,
                    'detection': detection
                })
            elif vertical_distance < 100 and horizontal_distance > -100:
                # Below the label (common in forms)
                candidates.append({
                    'text': text,
                    'confidence': detection.confidence,
                    'distance': vertical_distance + abs(horizontal_distance) * 0.5,
                    'detection': detection
                })

        if candidates:
            # Sort by distance and confidence
            candidates.sort(key=lambda x: (x['distance'], -x['confidence']))
            return candidates[0]['text']

        return None

    def post_process_extracted_data(self, form_data: Dict[str, str], detections: List[TextDetection]) -> Dict[str, str]:
        """
        Post-process extracted data to clean and validate
        """
        processed_data = {}

        for field, value in form_data.items():
            if field == 'phone_number':
                # Clean phone numbers
                cleaned = re.sub(r'[^\d]', '', value)
                if len(cleaned) >= 10:
                    processed_data['phone_number'] = cleaned
            elif field == 'email_address':
                # Validate email format
                if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', value):
                    processed_data['email_address'] = value
            elif field in ['birth_date', 'date_signed']:
                # Clean dates
                cleaned_date = self.clean_date_format(value)
                if cleaned_date:
                    processed_data[field] = cleaned_date
            elif field in ['annual_premium', 'planned_modal_premium']:
                # Clean monetary amounts
                cleaned_amount = re.sub(r'[^\d.,]', '', value)
                if cleaned_amount:
                    processed_data[field] = cleaned_amount
            else:
                processed_data[field] = value.strip()

        # Try to extract any missed handwritten text that looks like names
        if 'proposed_insured_name' not in processed_data:
            name = self.extract_likely_name(detections)
            if name:
                processed_data['proposed_insured_name'] = name

        return processed_data

    def clean_date_format(self, date_string: str) -> Optional[str]:
        """Clean and standardize date formats"""
        # Remove extra characters
        cleaned = re.sub(r'[^\d/\-\s]', '', date_string.strip())

        # Common date patterns
        date_patterns = [
            r'\d{1,2}/\d{1,2}/\d{2,4}',
            r'\d{1,2}-\d{1,2}-\d{2,4}',
            r'\d{2,4}/\d{1,2}/\d{1,2}',
            r'\d{2,4}-\d{1,2}-\d{1,2}'
        ]

        for pattern in date_patterns:
            match = re.search(pattern, cleaned)
            if match:
                return match.group()

        return None

    def extract_likely_name(self, detections: List[TextDetection]) -> Optional[str]:
        """Extract text that likely represents a name"""
        name_candidates = []

        for detection in detections:
            text = detection.text.strip()

            # Look for text that could be a name
            if (len(text) > 2 and
                    text.replace(' ', '').isalpha() and
                    len(text.split()) <= 4 and
                    not any(re.search(pattern, text.lower()) for patterns in self.field_patterns.values() for pattern in
                            patterns)):
                name_candidates.append({
                    'text': text,
                    'confidence': detection.confidence,
                    'length': len(text)
                })

        if name_candidates:
            # Prefer longer names with higher confidence
            name_candidates.sort(key=lambda x: (x['length'], x['confidence']), reverse=True)
            return name_candidates[0]['text']

        return None

    def process_form_enhanced(self, image_path: str) -> Dict[str, str]:
        """
        Enhanced form processing with multiple OCR strategies
        """
        self.logger.info(f"Processing: {image_path}")

        try:
            # For now, we'll skip tesseract and use only EasyOCR since tesseract is not installed
            processed_print, processed_handwritten = self.preprocess_image_advanced(image_path)

            # Extract text using EasyOCR only (since tesseract is not available)
            all_detections = []

            print("Extracting text using EasyOCR...")
            easyocr_detections = self.extract_text_with_regions(processed_handwritten, 'easyocr')
            all_detections.extend(easyocr_detections)

            # If we have detections, proceed
            if not all_detections:
                print("No text detected. Trying with original image...")
                # Try with original image
                original = cv2.imread(image_path)
                gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
                easyocr_detections = self.extract_text_with_regions(gray, 'easyocr')
                all_detections.extend(easyocr_detections)

            print(f"Found {len(all_detections)} text detections")

            # Merge and deduplicate
            final_detections = self.merge_and_deduplicate_detections(all_detections)

            print(f"After deduplication: {len(final_detections)} unique detections")

            # Extract structured data
            form_data = self.extract_structured_data(final_detections)

            # Add metadata
            form_data['source_file'] = os.path.basename(image_path)
            form_data['total_detections'] = len(final_detections)

            # Save enhanced annotated image
            self.save_enhanced_annotated_image(image_path, final_detections, form_data)

            return form_data

        except Exception as e:
            self.logger.error(f"Error processing {image_path}: {str(e)}")
            return {'source_file': os.path.basename(image_path), 'error': str(e)}

    def save_enhanced_annotated_image(self, image_path: str, detections: List[TextDetection],
                                      form_data: Dict[str, str]):
        """Save annotated image with better visualization"""
        image = cv2.imread(image_path)
        filename = os.path.basename(image_path)

        # Different colors for different methods
        colors = {
            'tesseract': (0, 255, 0),  # Green
            'easyocr': (255, 0, 0),  # Blue
            'field_label': (0, 0, 255),  # Red
            'field_value': (255, 255, 0)  # Cyan
        }

        # Draw all detections
        for detection in detections:
            x, y, w, h = detection.bbox
            text = detection.text

            # Choose color based on method
            color = colors.get('easyocr' if 'easyocr' in detection.method else 'tesseract', (128, 128, 128))

            # Check if this text is a recognized field
            is_field_value = False
            for field_name, field_value in form_data.items():
                if field_value == text and field_name != 'source_file':
                    color = colors['field_value']
                    is_field_value = True
                    break

            # Draw bounding box
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

            # Add text label
            label = f"{text[:15]}{'...' if len(text) > 15 else ''} ({detection.confidence:.1f}%)"

            # Add background for text
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(image, (x, y - text_height - 5), (x + text_width, y), color, -1)
            cv2.putText(image, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Save annotated image
        output_path = os.path.join(FORMS_PROCESSED_DIR, f"enhanced_annotated_{filename}")
        cv2.imwrite(output_path, image)

        # Also save field mapping info
        info_path = os.path.join(FORMS_PROCESSED_DIR, f"extracted_info_{filename.split('.')[0]}.txt")
        with open(info_path, 'w') as f:
            f.write("EXTRACTED FORM DATA:\n")
            f.write("=" * 30 + "\n")
            for field, value in form_data.items():
                if field not in ['source_file', 'total_detections']:
                    f.write(f"{field}: {value}\n")

            f.write(f"\nTotal text detections: {form_data.get('total_detections', 0)}\n")

            f.write("\nALL DETECTED TEXT:\n")
            f.write("-" * 20 + "\n")
            for det in detections:
                f.write(f"'{det.text}' (confidence: {det.confidence:.1f}%, method: {det.method})\n")

    def process_all_forms_enhanced(self) -> pd.DataFrame:
        """Process all forms with enhanced accuracy"""
        all_data = []

        # Get all image files
        image_files = [f for f in os.listdir(FORMS_INPUT_DIR)
                       if f.lower().endswith(SUPPORTED_FORMATS)]

        if not image_files:
            print("No image files found in the input directory!")
            return pd.DataFrame()

        print(f"Processing {len(image_files)} forms with EasyOCR (Tesseract not available)...")

        for image_file in image_files:
            image_path = os.path.join(FORMS_INPUT_DIR, image_file)
            try:
                form_data = self.process_form_enhanced(image_path)
                all_data.append(form_data)
                print(f"✓ Processed: {image_file}")

                # Print extracted data for this form
                print(
                    f"  Extracted fields: {list(k for k in form_data.keys() if k not in ['source_file', 'total_detections', 'error'])}")

            except Exception as e:
                print(f"✗ Error processing {image_file}: {str(e)}")
                all_data.append({'source_file': image_file, 'error': str(e)})

        if all_data:
            df = pd.DataFrame(all_data)
            return df
        else:
            return pd.DataFrame()

    def save_to_csv_enhanced(self, df: pd.DataFrame, filename: str = "enhanced_extracted_data.csv"):
        """Save with better formatting and validation report"""
        if df.empty:
            print("No data to save!")
            return

        # Clean up column names for better readability
        column_mapping = {
            'proposed_insured_name': 'Name',
            'birth_date': 'Birth Date',
            'phone_number': 'Phone Number',
            'email_address': 'Email Address',
            'address': 'Address',
            'id_number': 'ID Number',
            'status': 'Marital Status',
            'occupation': 'Occupation',
            'annual_premium': 'Annual Premium',
            'planned_modal_premium': 'Planned Modal Premium',
            'payment_mode': 'Payment Mode',
            'signature': 'Signature',
            'date_signed': 'Date Signed',
            'source_file': 'Source File'
        }

        # Rename columns
        df_clean = df.copy()
        df_clean.rename(columns=column_mapping, inplace=True)

        # Save main CSV
        output_path = os.path.join(OUTPUT_DIR, filename)
        df_clean.to_csv(output_path, index=False)

        # Generate summary report
        report_path = os.path.join(OUTPUT_DIR, "extraction_report.txt")
        with open(report_path, 'w') as f:
            f.write("FORM EXTRACTION REPORT\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Total forms processed: {len(df)}\n")
            f.write(f"Forms with errors: {df['error'].notna().sum() if 'error' in df.columns else 0}\n\n")

            f.write("FIELD EXTRACTION STATISTICS:\n")
            f.write("-" * 30 + "\n")
            for col in df_clean.columns:
                if col not in ['Source File', 'error', 'total_detections']:
                    non_null_count = df_clean[col].notna().sum()
                    f.write(f"{col}: {non_null_count}/{len(df)} ({non_null_count / len(df) * 100:.1f}%)\n")

            f.write(f"\nDetailed results saved to: {output_path}\n")
            f.write(f"Annotated images saved to: {FORMS_PROCESSED_DIR}\n")

        print(f"✓ Enhanced data saved to: {output_path}")
        print(f"✓ Report saved to: {report_path}")
        print(f"✓ Processed {len(df)} forms")
        print(
            f"✓ Extracted fields: {[col for col in df_clean.columns if col not in ['Source File', 'error', 'total_detections']]}")