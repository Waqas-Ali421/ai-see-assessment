"""
AI.SEE Assessment - YOLO Model Inference and ONNX Conversion
============================================================

This script demonstrates:
1. Loading and running inference with a PyTorch YOLO model
2. Converting the PyTorch model to ONNX format
3. Running inference with the converted ONNX model
4. Comparing results between both approaches

Author: AI Assessment Candidate
Date: September 2025
"""

import torch
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path
import time
import json

class YOLOAssessment:
    def __init__(self, model_path="yolo11n.pt", image_path="image-2.png"):
        """
        Initialize the YOLO Assessment class
        
        Args:
            model_path (str): Path to the PyTorch YOLO model
            image_path (str): Path to the input image
        """
        self.model_path = model_path
        self.image_path = image_path
        self.onnx_path = "yolo11n.onnx"
        self.pytorch_model = None
        self.onnx_session = None
        
        # Verify files exist
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
            
        print(f"✓ Model file found: {model_path}")
        print(f"✓ Image file found: {image_path}")
    
    def load_pytorch_model(self):
        """Load the PyTorch YOLO model"""
        print("\n" + "="*50)
        print("STEP 1: Loading PyTorch YOLO Model")
        print("="*50)
        
        try:
            self.pytorch_model = YOLO(self.model_path)
            print(f"✓ Successfully loaded PyTorch model: {self.model_path}")
            print(f"Model type: {type(self.pytorch_model)}")
            return True
        except Exception as e:
            print(f"✗ Error loading PyTorch model: {e}")
            return False
    
    def run_pytorch_inference(self):
        """Run inference using the PyTorch model"""
        print("\n" + "="*50)
        print("STEP 2: PyTorch Model Inference")
        print("="*50)
        
        if self.pytorch_model is None:
            print("✗ PyTorch model not loaded!")
            return None
        
        try:
            # Run inference
            start_time = time.time()
            results = self.pytorch_model(self.image_path)
            inference_time = time.time() - start_time
            
            print(f"✓ PyTorch inference completed in {inference_time:.4f} seconds")
            
            # Extract results
            result = results[0]  # Get first (and only) result
            boxes = result.boxes
            
            if boxes is not None:
                # Get detection data
                bboxes = boxes.xyxy.cpu().numpy()  # Bounding boxes
                confidences = boxes.conf.cpu().numpy()  # Confidence scores
                class_ids = boxes.cls.cpu().numpy().astype(int)  # Class IDs
                
                print(f"✓ Found {len(bboxes)} detections")
                
                # Print detection details
                for i, (bbox, conf, class_id) in enumerate(zip(bboxes, confidences, class_ids)):
                    class_name = self.pytorch_model.names[class_id]
                    x1, y1, x2, y2 = bbox
                    print(f"  Detection {i+1}: {class_name} ({conf:.3f}) - Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
                
                # Save annotated image
                annotated_img = result.plot()
                cv2.imwrite("pytorch_inference_result.jpg", annotated_img)
                print("✓ Saved annotated image: pytorch_inference_result.jpg")
                
                return {
                    'bboxes': bboxes,
                    'confidences': confidences,
                    'class_ids': class_ids,
                    'class_names': [self.pytorch_model.names[id] for id in class_ids],
                    'inference_time': inference_time
                }
            else:
                print("✓ No detections found in the image")
                return {'detections': 0, 'inference_time': inference_time}
                
        except Exception as e:
            print(f"✗ Error during PyTorch inference: {e}")
            return None
    
    def convert_to_onnx(self):
        """Convert PyTorch model to ONNX format"""
        print("\n" + "="*50)
        print("STEP 3: Converting PyTorch Model to ONNX")
        print("="*50)
        
        if self.pytorch_model is None:
            print("✗ PyTorch model not loaded!")
            return False
        
        try:
            # Export to ONNX
            success = self.pytorch_model.export(format='onnx', imgsz=640)
            
            if success:
                # The exported file will be named based on the original model
                expected_onnx_path = self.model_path.replace('.pt', '.onnx')
                
                if Path(expected_onnx_path).exists():
                    self.onnx_path = expected_onnx_path
                    print(f"✓ Successfully converted model to ONNX: {self.onnx_path}")
                    
                    # Verify ONNX model
                    onnx_model = onnx.load(self.onnx_path)
                    onnx.checker.check_model(onnx_model)
                    print("✓ ONNX model validation passed")
                    
                    return True
                else:
                    print(f"✗ Expected ONNX file not found: {expected_onnx_path}")
                    return False
            else:
                print("✗ ONNX export failed")
                return False
                
        except Exception as e:
            print(f"✗ Error during ONNX conversion: {e}")
            return False
    
    def load_onnx_model(self):
        """Load the ONNX model for inference"""
        print("\n" + "="*50)
        print("STEP 4: Loading ONNX Model")
        print("="*50)
        
        try:
            # Create ONNX Runtime session
            self.onnx_session = ort.InferenceSession(self.onnx_path)
            
            print(f"✓ Successfully loaded ONNX model: {self.onnx_path}")
            
            # Print model info
            input_info = self.onnx_session.get_inputs()[0]
            output_info = self.onnx_session.get_outputs()[0]
            
            print(f"Input shape: {input_info.shape}")
            print(f"Input type: {input_info.type}")
            print(f"Output shape: {output_info.shape}")
            print(f"Output type: {output_info.type}")
            
            return True
            
        except Exception as e:
            print(f"✗ Error loading ONNX model: {e}")
            return False
    
    def preprocess_image_for_onnx(self):
        """Preprocess image for ONNX inference"""
        # Load image
        image = cv2.imread(self.image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size (640x640 for YOLO)
        input_size = 640
        resized = cv2.resize(image_rgb, (input_size, input_size))
        
        # Normalize and transpose
        input_array = resized.astype(np.float32) / 255.0
        input_array = np.transpose(input_array, (2, 0, 1))  # HWC to CHW
        input_array = np.expand_dims(input_array, axis=0)  # Add batch dimension
        
        return input_array, image.shape[:2]  # Return original image dimensions
    
    def run_onnx_inference(self):
        """Run inference using the ONNX model"""
        print("\n" + "="*50)
        print("STEP 5: ONNX Model Inference")
        print("="*50)
        
        if self.onnx_session is None:
            print("✗ ONNX model not loaded!")
            return None
        
        try:
            # Preprocess image
            input_array, orig_shape = self.preprocess_image_for_onnx()
            
            # Run inference
            start_time = time.time()
            input_name = self.onnx_session.get_inputs()[0].name
            outputs = self.onnx_session.run(None, {input_name: input_array})
            inference_time = time.time() - start_time
            
            print(f"✓ ONNX inference completed in {inference_time:.4f} seconds")
            print(f"Output shape: {outputs[0].shape}")
            
            # Process outputs (simplified - actual YOLO post-processing would be more complex)
            # This is a basic demonstration - full YOLO post-processing would include NMS, etc.
            output = outputs[0][0]  # Remove batch dimension
            
            print(f"✓ ONNX inference successful")
            print(f"Raw output tensor shape: {output.shape}")
            
            return {
                'raw_output': output,
                'inference_time': inference_time,
                'input_shape': input_array.shape,
                'output_shape': outputs[0].shape
            }
            
        except Exception as e:
            print(f"✗ Error during ONNX inference: {e}")
            return None
    
    def compare_results(self, pytorch_results, onnx_results):
        """Compare results from PyTorch and ONNX inference"""
        print("\n" + "="*50)
        print("STEP 6: Results Comparison")
        print("="*50)
        
        if pytorch_results is None or onnx_results is None:
            print("✗ Cannot compare results - one or both inferences failed")
            return
        
        print("PyTorch Results:")
        if 'detections' in pytorch_results and pytorch_results['detections'] == 0:
            print("  - No detections found")
        elif 'bboxes' in pytorch_results:
            print(f"  - Detections: {len(pytorch_results['bboxes'])}")
            print(f"  - Classes: {pytorch_results['class_names']}")
        print(f"  - Inference time: {pytorch_results['inference_time']:.4f}s")
        
        print("\nONNX Results:")
        print(f"  - Raw output shape: {onnx_results['output_shape']}")
        print(f"  - Inference time: {onnx_results['inference_time']:.4f}s")
        
        # Performance comparison
        if 'inference_time' in pytorch_results and 'inference_time' in onnx_results:
            pytorch_time = pytorch_results['inference_time']
            onnx_time = onnx_results['inference_time']
            speedup = pytorch_time / onnx_time if onnx_time > 0 else 0
            print(f"\nPerformance Comparison:")
            print(f"  - PyTorch: {pytorch_time:.4f}s")
            print(f"  - ONNX: {onnx_time:.4f}s")
            print(f"  - Speedup: {speedup:.2f}x")
    
    def run_full_assessment(self):
        """Run the complete assessment pipeline"""
        print("AI.SEE Assessment - YOLO Model Inference and ONNX Conversion")
        print("=" * 70)
        print("This assessment demonstrates AI-assisted coding using Cursor Pro")
        print("=" * 70)
        
        # Step 1: Load PyTorch model
        if not self.load_pytorch_model():
            return False
        
        # Step 2: Run PyTorch inference
        pytorch_results = self.run_pytorch_inference()
        
        # Step 3: Convert to ONNX
        if not self.convert_to_onnx():
            return False
        
        # Step 4: Load ONNX model
        if not self.load_onnx_model():
            return False
        
        # Step 5: Run ONNX inference
        onnx_results = self.run_onnx_inference()
        
        # Step 6: Compare results
        self.compare_results(pytorch_results, onnx_results)
        
        print("\n" + "="*70)
        print("✓ Assessment completed successfully!")
        print("="*70)
        
        return True

def main():
    """Main function to run the assessment"""
    try:
        # Initialize assessment
        assessment = YOLOAssessment(
            model_path="yolo11n.pt",
            image_path="image-2.png"  # Using the sample image from the project
        )
        
        # Run full assessment
        success = assessment.run_full_assessment()
        
        if success:
            print("\n🎉 All tasks completed successfully!")
            print("\nFiles generated:")
            print("- pytorch_inference_result.jpg (annotated image from PyTorch)")
            print("- yolo11n.onnx (converted ONNX model)")
        else:
            print("\n❌ Assessment failed. Please check the error messages above.")
            
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")

if __name__ == "__main__":
    main()
