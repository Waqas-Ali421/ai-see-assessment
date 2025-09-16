# AI.SEE Assessment - YOLO Model Inference and ONNX Conversion

This project demonstrates the complete pipeline for running YOLO model inference and converting PyTorch models to ONNX format, as required for the Elunic AI.SEE assessment.

## 🎯 Assessment Objectives

1. **PyTorch Inference**: Load and run inference with the provided YOLO v11 model
2. **ONNX Conversion**: Convert the PyTorch model to ONNX format
3. **ONNX Inference**: Run inference using the converted ONNX model
4. **Comparison**: Compare results and performance between both approaches

## 📁 Project Structure

```
Upwork Ivana Task/
├── yolo11n.pt                    # Pre-trained YOLO v11 Nano model
├── image-2.png                   # Sample image for testing
├── ai_see_assessment.py          # Main assessment script
├── requirements.txt              # Python dependencies
├── setup.py                     # Environment setup script
├── README.md                    # This file
├── Assessment AI.SEE 1_2.png    # Assessment requirements (part 1)
└── Assessment AI.SEE 2_2.png    # Assessment requirements (part 2)
```

## 🚀 Quick Start

### Option 1: Automated Setup

```bash
python setup.py
python ai_see_assessment.py
```

### Option 2: Manual Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run the assessment
python ai_see_assessment.py
```

## 📋 Requirements

- Python 3.8 or higher
- CUDA-compatible GPU (optional, but recommended)
- At least 2GB of free disk space

## 📦 Dependencies

- **torch**: PyTorch deep learning framework
- **ultralytics**: YOLO implementation and utilities
- **onnx**: ONNX model format support
- **onnxruntime**: ONNX model inference runtime
- **opencv-python**: Computer vision utilities
- **matplotlib**: Plotting and visualization
- **numpy**: Numerical computing
- **pillow**: Image processing

## 🔍 Assessment Implementation

### Step 1: PyTorch Model Loading

- Loads the `yolo11n.pt` model using Ultralytics YOLO
- Validates model structure and capabilities

### Step 2: PyTorch Inference

- Runs object detection on the sample image
- Extracts bounding boxes, confidence scores, and class labels
- Saves annotated output image with detections

### Step 3: ONNX Conversion

- Converts PyTorch model to ONNX format
- Validates the converted model structure
- Ensures compatibility for inference

### Step 4: ONNX Inference

- Loads the converted ONNX model
- Preprocesses input image to match model requirements
- Runs inference and processes raw outputs

### Step 5: Results Comparison

- Compares detection results between PyTorch and ONNX
- Analyzes performance differences
- Provides detailed metrics and timing

## 🎥 AI-Assisted Development

This project was developed using **Cursor Pro** with AI assistance, demonstrating:

- **Intelligent Code Generation**: AI-powered code completion and suggestions
- **Error Detection**: Real-time error identification and fixes
- **Documentation**: Automated comment and documentation generation
- **Optimization**: Performance improvements and best practices

## 📊 Expected Outputs

After running the assessment, you'll get:

1. **Console Output**: Detailed step-by-step progress and results
2. **Annotated Image**: `pytorch_inference_result.jpg` with detected objects
3. **ONNX Model**: `yolo11n.onnx` converted model file
4. **Performance Metrics**: Timing comparisons between PyTorch and ONNX

## 🐛 Troubleshooting

### Common Issues:

1. **CUDA Not Available**: The code will automatically fall back to CPU
2. **Memory Issues**: Reduce batch size or use smaller input images
3. **Missing Dependencies**: Run `pip install -r requirements.txt`
4. **Model Loading Errors**: Ensure `yolo11n.pt` is in the project directory

### Debug Mode:

Add `--debug` flag for verbose output:

```bash
python ai_see_assessment.py --debug
```

## 📈 Performance Notes

- **PyTorch**: Full framework overhead, more memory usage
- **ONNX**: Optimized for inference, typically faster and more efficient
- **Expected Speedup**: 1.5-3x faster inference with ONNX on CPU

## 🎯 Assessment Evaluation Criteria

✅ **Completeness**: Both PyTorch and ONNX inference working  
✅ **Environment Setup**: Clean installation from scratch  
✅ **AI Tool Usage**: Effective use of Cursor Pro for development  
✅ **Code Quality**: Clean, documented, and maintainable code  
✅ **Output Correctness**: Accurate detection results and comparisons

## 🤝 Contact

This assessment was completed as part of the Elunic AI.SEE team application process.

---

_Developed with ❤️ using Cursor Pro AI assistance_
