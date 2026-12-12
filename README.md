# FaceLab — Face Detection and Recognition

A local Streamlit application for detecting faces in images and videos and,
optionally, matching faces against people who agreed to be registered. It uses
OpenCV YuNet for face locations and SFace for pretrained 128-value face
embeddings. Embeddings and names are stored in a local SQLite database.

## Features

- Detect multiple faces in JPG, PNG, and WEBP images with YuNet confidence scores.
- Process MP4, MOV, AVI, and MKV videos into downloadable annotated MP4 files.
- Register consenting people from reference images and store embeddings (not the
  original enrollment photos).
- Compare faces using cosine similarity with a configurable threshold; unmatched
  faces are labelled **Unknown Person**.
- Review recent image/video results, download processed images, and delete one or
  all registered identities.
- Process data locally; no face image or embedding is sent to a recognition API.

## Project layout

```text
Face Detection and Recognition/
├── app.py
├── download_models.py
├── requirements.txt
├── README.md
├── modules/
│   ├── database.py
│   ├── face_detection.py
│   ├── face_recognition.py
│   └── video_processing.py
├── tests/
│   └── test_face_modules.py
├── assets/
│   └── models/                 # downloaded YuNet and SFace ONNX files
├── dataset/
│   └── face_registry.sqlite3   # local biometric embeddings
└── outputs/                    # processed videos
```

## Windows and VS Code setup

Install Python 3.10 or newer (the existing project environment uses Python 3.13)
and the VS Code Python extension. Open this folder in VS Code, then open
**Terminal → New Terminal** and run these PowerShell commands:

```powershell
cd "$HOME\Desktop\Face Detection and Recognition"
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\streamlit.exe run app.py
```

If you have a different Python version, change `py -3.13` to the version
installed on your machine. In VS Code, select
`.venv\Scripts\python.exe` using **Python: Select Interpreter**.

The model setup downloads the OpenCV Zoo YuNet and SFace ONNX files into
`assets\models`. It requires an internet connection once; processing after
download is local. If model downloads are interrupted, run
`.\.venv\Scripts\python.exe download_models.py` again.

The app opens at `http://localhost:8501`. Stop it with **Ctrl+C**.

## Use the application

1. **Image Face Detection:** upload an image and select **Detect faces**.
2. **Video Face Detection:** upload a clip and select **Process video**. Enable
   recognition if registered people should be matched in the output.
3. **Register a Person:** enter a name, check the consent confirmation, then add
   one or more clear reference images. Each image must contain exactly one face.
4. **Face Recognition:** upload an image and adjust the cosine similarity
   threshold. A stricter threshold reduces uncertain matches but can miss genuine
   matches.
5. **Detection Results:** review recent results. Use the download buttons on the
   image and video pages to save processed files.
6. Delete an identity or all registered data from **Register a Person**.

## Recognition and limitations

YuNet detects faces and returns a detector confidence score. SFace aligns each
detected face using YuNet's landmarks and produces a normalized 128-dimensional
embedding. The app compares that vector with each locally stored embedding using
cosine similarity. The initial acceptance threshold is `0.363`; increasing it is
stricter. Similarity is not a probability, and this threshold is not a guarantee
of identity.

Results vary with image quality, face size, pose, illumination, and the number
and diversity of consented reference images. Validate the threshold using
representative data before interpreting matches. This educational application
must not be used for surveillance, access control, employment, law enforcement,
or other high-impact decisions.

## Privacy and data management

- Only enroll people who have explicitly agreed to this use.
- Uploaded images and videos are processed locally. Original enrollment images
  are not retained.
- Registered names and face embeddings are stored in
  `dataset\face_registry.sqlite3`; processed videos are saved in `outputs\`.
- Face embeddings are sensitive biometric data. Restrict access to this folder,
  back it up only when necessary, and delete identities when no longer needed.
- Use **Delete all registered face data** to remove all identity records and
  embeddings. To also remove processed clips, delete the specific files in
  `outputs\`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover YuNet loading and empty-frame detection, embedding persistence and
validation, consent enforcement, and MP4 video processing. The model download
step must be completed before running the suite.
