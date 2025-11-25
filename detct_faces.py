import cv2
import numpy as np
import argparse
import os

def detect_faces(image, net, min_confidence=0.5):
    (h, w) = image.shape[:2]
    
    # Preprocess the image: resize to 300x300, mean subtraction
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
        (300, 300), (104.0, 177.0, 123.0))
    
    # Pass the blob through the network and obtain the detections
    net.setInput(blob)
    detections = net.forward()
    
    # Loop over the detections
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        # Filter out weak detections
        if confidence > min_confidence:
            # Compute the (x, y)-coordinates of the bounding box
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            
            # Draw the bounding box and confidence
            text = "{:.2f}%".format(confidence * 100)
            y = startY - 10 if startY - 10 > 10 else startY + 10
            cv2.rectangle(image, (startX, startY), (endX, endY),
                (0, 0, 255), 2)
            cv2.putText(image, text, (startX, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
    
    return image

def main():
    parser = argparse.ArgumentParser(description="Face Detection using OpenCV DNN")
    parser.add_argument("-i", "--image", type=str, help="Path to input image file. If not provided, webcam will be used.")
    parser.add_argument("-c", "--confidence", type=float, default=0.5, help="Minimum probability to filter weak detections")
    parser.add_argument("-p", "--prototxt", type=str, default="deploy.prototxt", help="Path to Caffe 'deploy' prototxt file")
    parser.add_argument("-m", "--model", type=str, default="res10_300x300_ssd_iter_140000.caffemodel", help="Path to Caffe pre-trained model")
    parser.add_argument("-o", "--output", type=str, help="Path to save the output image instead of displaying it.")
    
    args = parser.parse_args()
    
    # Check if model files exist
    if not os.path.exists(args.prototxt) or not os.path.exists(args.model):
        print(f"Error: Model files not found. Please run 'python download_models.py' first.")
        return

    print("[INFO] loading model...")
    net = cv2.dnn.readNetFromCaffe(args.prototxt, args.model)
    
    if args.image:
        # Image mode
        if not os.path.exists(args.image):
            print(f"Error: Image file '{args.image}' not found.")
            return
            
        print("[INFO] loading image...")
        image = cv2.imread(args.image)
        if image is None:
            print("Error: Could not read image.")
            return
            
        output = detect_faces(image, net, args.confidence)
        
        if args.output:
            cv2.imwrite(args.output, output)
            print(f"[INFO] Output saved to {args.output}")
        else:
            cv2.imshow("Output", output)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
    else:
        # Webcam mode
        print("[INFO] starting video stream...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return
            
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame.")
                break
                
            output = detect_faces(frame, net, args.confidence)
            
            cv2.imshow("Frame", output)
            key = cv2.waitKey(1) & 0xFF
            
            # Press 'q' to quit
            if key == ord("q"):
                break
                
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
