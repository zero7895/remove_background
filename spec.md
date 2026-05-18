# AI Background Removal Pipeline Specification

## Project Goal

Build a high-quality AI background removal pipeline in Python.

The system should:

* Batch process all images inside `input_files/`
* Automatically remove image backgrounds
* Export transparent PNG files into `output_files/`
* Preserve original image quality and dimensions
* Generate smart filenames automatically based on image content

The final quality should aim to be close to professional tools such as:

* remove.bg
* Photoshop AI Remove Background
* Canva AI Background Removal

Quality is more important than processing speed.

---

# Folder Structure

project/

├── remove_bg.py
├── requirements.txt
├── README.md
├── input_files/
└── output_files/

---

# Input Requirements

* Read all image files from `input_files/`
* Support:

  * jpg
  * jpeg
  * png
  * webp

The program should automatically process all images in batch mode.

---

# Output Requirements

* Output format must always be transparent PNG
* Export files into `output_files/`
* Preserve:

  * original dimensions
  * original resolution
  * original image quality
  * original aspect ratio

The program must NOT:

* resize images
* crop images
* compress image quality
* alter colors unnecessarily

Only modify:

* alpha transparency
* background removal related pixels

---

# Background Removal Requirements

The background is usually:

* white
* black
* near solid color

However:

DO NOT simply convert white or black pixels into transparency.

The system must:

* intelligently detect foreground subject
* perform proper segmentation
* preserve edges naturally
* preserve hair details
* preserve semi-transparent regions
* minimize edge artifacts
* avoid white edges
* avoid black edges
* avoid aggressive cutouts
* avoid jagged edges

The solution should prioritize:

1. segmentation quality
2. natural edges
3. realistic alpha matte
4. detail preservation

---

# Recommended Technical Approaches

Preferred solutions:

* rembg
* BiRefNet
* RMBG
* SAM
* U2Net
* ISNet
* MODNet
* alpha matting refinement

Post-processing improvements are encouraged:

* feathering
* morphology cleanup
* edge refinement
* alpha matting
* anti-white-edge cleanup

Avoid simplistic approaches:

* threshold only
* contour-only extraction
* color keying only
* simple white-to-transparent conversion

---

# Filename Generation Requirements

## Smart Filename Generation

Do NOT keep original filenames.

The system should automatically generate filenames based on:

1. OCR detected text inside the image
2. If OCR fails:
   use AI image captioning / image understanding

Example outputs:

* 開心_20260511_1020.png
* Family_20260511_1020.png
* 母親節快樂_20260511_1020.png

---

# Filename Rules

Format:

<content>_YYYYMMDD_HHMM.png

Example:

happy_20260511_1020.png

Requirements:

* Support Chinese filenames
* Remove invalid filename characters
* Keep filenames concise
* Maximum 20 characters before timestamp
* Avoid duplicate filenames
* Replace spaces with underscores if needed

---

# OCR / Caption Requirements

Preferred OCR solutions:

* PaddleOCR
* EasyOCR
* pytesseract

If no readable text exists:

* use image captioning
* generate short descriptive filename

Preferred image understanding models:

* Florence-2
* BLIP
* Qwen-VL
* local lightweight caption models

Filename should describe:

* the most important visible concept
* or the main text shown in image

---

# Performance Requirements

The system should:

* support batch processing
* print progress logs
* show current processing filename
* gracefully skip broken files
* continue processing even if one image fails

Example logs:

[1/10] Processing IMG_001.jpg
[2/10] Removing background...
[3/10] Generating filename...
[4/10] Export completed

---

# Platform Requirements

Target platform:

* macOS
* Apple Silicon preferred
* MacBook Air M-series compatible

Python version:

* Python 3.11+

The solution should preferably run locally without external paid APIs.

---

# Deliverables

The AI agent should generate:

1. Complete Python implementation
2. requirements.txt
3. README.md
4. executable script
5. clean project structure

The final command should be:

python remove_bg.py

and automatically process all files in `input_files/`.

---

# Code Quality Requirements

The code should:

* be modular
* be production-oriented
* avoid hardcoded values
* use functions/classes where appropriate
* separate:

  * background removal
  * OCR
  * filename generation
  * image export
  * utility functions

Please include:

* comments
* error handling
* clear structure

---

# IMPORTANT

Do not simplify requirements.

Do not replace AI segmentation with simple thresholding.

Prioritize output quality over speed.

This project should aim for near-production quality.

Avoid demo-level implementations.
