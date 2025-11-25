import requests
import os

def download_file(url, filename):
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(1024):
                f.write(chunk)
        print(f"Downloaded {filename}")
    else:
        print(f"Failed to download {filename}")

def main():
    # URLs for the model files
    # Using a reliable source for the OpenCV face detector model
    proto_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
    model_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

    if not os.path.exists("deploy.prototxt"):
        download_file(proto_url, "deploy.prototxt")
    else:
        print("deploy.prototxt already exists.")

    if not os.path.exists("res10_300x300_ssd_iter_140000.caffemodel"):
        download_file(model_url, "res10_300x300_ssd_iter_140000.caffemodel")
    else:
        print("res10_300x300_ssd_iter_140000.caffemodel already exists.")

if __name__ == "__main__":
    main()
