import os
import sys
from config import *


def test_imports():
    """Test all imports one by one"""
    print("🔍 Testing imports...")

    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False

    try:
        import pytesseract
        print("✅ Pytesseract imported successfully")
    except ImportError as e:
        print(f"❌ Pytesseract import failed: {e}")
        return False

    try:
        import easyocr
        print("✅ EasyOCR imported successfully")
    except ImportError as e:
        print(f"❌ EasyOCR import failed: {e}")
        return False

    try:
        import pandas as pd
        print("✅ Pandas imported successfully")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False

    try:
        import numpy as np
        print("✅ Numpy imported successfully")
    except ImportError as e:
        print(f"❌ Numpy import failed: {e}")
        return False

    try:
        from PIL import Image
        print("✅ PIL imported successfully")
    except ImportError as e:
        print(f"❌ PIL import failed: {e}")
        return False

    return True


def test_config():
    """Test config import and directory structure"""
    print("\n🔍 Testing configuration...")

    try:

        print("✅ Config imported successfully")
        print(f"📁 Base directory: {BASE_DIR}")
        print(f"📁 Input directory: {FORMS_INPUT_DIR}")
        print(f"📁 Output directory: {OUTPUT_DIR}")
        print(f"📁 Processed directory: {FORMS_PROCESSED_DIR}")

        # Check if directories exist
        if os.path.exists(FORMS_INPUT_DIR):
            print(f"✅ Input directory exists: {FORMS_INPUT_DIR}")
        else:
            print(f"❌ Input directory missing: {FORMS_INPUT_DIR}")
            return False

        if os.path.exists(OUTPUT_DIR):
            print(f"✅ Output directory exists: {OUTPUT_DIR}")
        else:
            print(f"❌ Output directory missing: {OUTPUT_DIR}")
            return False

        return True

    except ImportError as e:
        print(f"❌ Config import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Config error: {e}")
        return False


def test_form_processor():
    """Test form processor import"""
    print("\n🔍 Testing form processor import...")

    try:
        from form_processor import EnhancedFormProcessor
        print("✅ EnhancedFormProcessor imported successfully")

        # Try to create an instance
        processor = EnhancedFormProcessor(debug=True)
        print("✅ EnhancedFormProcessor instance created successfully")
        return True

    except ImportError as e:
        print(f"❌ Form processor import failed: {e}")
        print("💡 Make sure you replaced form_processor.py with the enhanced version")
        return False
    except Exception as e:
        print(f"❌ Form processor error: {e}")
        return False


def check_images():
    """Check for images in input directory"""
    print("\n🔍 Checking for images...")

    try:
        from config import FORMS_INPUT_DIR, SUPPORTED_FORMATS

        if not os.path.exists(FORMS_INPUT_DIR):
            print(f"❌ Input directory doesn't exist: {FORMS_INPUT_DIR}")
            return False

        image_files = [f for f in os.listdir(FORMS_INPUT_DIR)
                       if f.lower().endswith(SUPPORTED_FORMATS)]

        print(f"📁 Input directory: {FORMS_INPUT_DIR}")
        print(f"📄 Supported formats: {SUPPORTED_FORMATS}")
        print(f"🖼️  Found {len(image_files)} image(s):")

        if image_files:
            for img in image_files:
                img_path = os.path.join(FORMS_INPUT_DIR, img)
                img_size = os.path.getsize(img_path) / 1024  # KB
                print(f"   • {img} ({img_size:.1f} KB)")
            return True
        else:
            print("❌ No images found!")
            print(f"📥 Please add images to: {FORMS_INPUT_DIR}")
            return False

    except Exception as e:
        print(f"❌ Error checking images: {e}")
        return False


def test_tesseract():
    """Test if Tesseract is properly installed"""
    print("\n🔍 Testing Tesseract installation...")

    try:
        import pytesseract

        # Try to get tesseract version
        version = pytesseract.get_tesseract_version()
        print(f"✅ Tesseract version: {version}")
        return True

    except Exception as e:
        print(f"❌ Tesseract test failed: {e}")
        print("💡 You may need to:")
        print("   • Install Tesseract OCR")
        print("   • Add Tesseract to your PATH")
        print("   • Set the tesseract path in main.py")
        return False


def main():
    print("=" * 60)
    print("🐛 DEBUG MODE - FORM DIGITIZATION TOOL")
    print("=" * 60)

    print(f"🐍 Python version: {sys.version}")
    print(f"📁 Current directory: {os.getcwd()}")
    print(f"📁 Script directory: {os.path.dirname(os.path.abspath(__file__))}")

    # Run all tests
    tests_passed = 0
    total_tests = 5

    if test_imports():
        tests_passed += 1

    if test_config():
        tests_passed += 1

    if test_form_processor():
        tests_passed += 1

    if check_images():
        tests_passed += 1

    if test_tesseract():
        tests_passed += 1

    print("\n" + "=" * 60)
    print(f"📊 DEBUG SUMMARY: {tests_passed}/{total_tests} tests passed")
    print("=" * 60)

    if tests_passed == total_tests:
        print("🎉 All tests passed! Let's try processing...")

        try:
            import config
            from enhanced_form_processor import EnhancedFormProcessor

            processor = EnhancedFormProcessor(debug=True)
            print("\n🔄 Starting form processing...")

            df = processor.process_all_forms_enhanced()

            if not df.empty:
                processor.save_to_csv_enhanced(df)
                print("✅ Processing completed successfully!")
            else:
                print("⚠️  No data was extracted")

        except Exception as e:
            print(f"❌ Error during processing: {e}")
            import traceback
            traceback.print_exc()

    else:
        print("❌ Some tests failed. Please fix the issues above before proceeding.")

    print("\n🏁 Debug session completed.")
    input("Press Enter to exit...")  # Keep window open


if __name__ == "__main__":
    main()