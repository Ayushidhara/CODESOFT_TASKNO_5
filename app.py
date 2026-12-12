"""Streamlit dashboard for local, consent-based face detection and recognition."""

from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st

from modules.database import FaceDatabase
from modules.face_detection import FaceDetector
from modules.face_recognition import FaceEmbeddingRecognizer
from modules.video_processing import process_video


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = ASSETS_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
DATABASE_PATH = DATASET_DIR / "face_registry.sqlite3"

st.set_page_config(
    page_title="FaceLab | Detection & Recognition",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1440px; padding-top: 2rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(128, 128, 128, .18); }
    .hero {
        padding: 1.8rem 2rem; border-radius: 18px;
        background: linear-gradient(120deg, #10243a, #174a58);
        color: #f7fbff; margin-bottom: 1.5rem;
    }
    .hero h1 { color: #f7fbff; margin: .2rem 0 .45rem; }
    .hero p { color: #d3e6ee; margin-bottom: 0; }
    .privacy-note {
        padding: .9rem 1rem; border-radius: 10px;
        background: rgba(37, 150, 128, .10);
        border: 1px solid rgba(37, 150, 128, .28);
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, .18);
        border-radius: 12px; padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATASET_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
database = FaceDatabase(DATABASE_PATH)


@st.cache_resource
def get_detector() -> FaceDetector:
    return FaceDetector(MODELS_DIR / "face_detection_yunet_2023mar.onnx")


@st.cache_resource
def get_recognizer() -> FaceEmbeddingRecognizer:
    return FaceEmbeddingRecognizer(
        MODELS_DIR / "face_recognition_sface_2021dec.onnx",
        database,
    )


def show_model_error(error: Exception) -> None:
    st.error(str(error))
    st.info("In the VS Code terminal, run `python download_models.py`, then retry.")


def render_home() -> None:
    identity_count, sample_count = database.statistics()
    st.markdown(
        """
        <div class="hero">
          <div>LOCAL COMPUTER VISION WORKSPACE</div>
          <h1>FaceLab</h1>
          <p>Detect faces in images and videos. With consent, compare faces against
          locally registered SFace embeddings.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    a, b, c = st.columns(3)
    a.metric("Registered people", identity_count)
    b.metric("Stored face embeddings", sample_count)
    c.metric("Recognition engine", "OpenCV SFace")
    st.markdown(
        '<div class="privacy-note"><b>Privacy first:</b> Only enroll people who '
        'have explicitly agreed. Uploaded originals are processed locally and are '
        'not retained; enrollment stores face embeddings, not the uploaded photos. '
        'Recognition is probabilistic and is not proof of identity.</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Choose a workspace")
    cards = st.columns(3)
    for column, title, description in zip(
        cards,
        ("Image detection", "Video detection", "Face recognition"),
        (
            "Find faces, inspect detection confidence, and save an annotated image.",
            "Process uploaded clips frame-by-frame and download the annotated video.",
            "Compare faces to consenting, locally registered people.",
        ),
    ):
        with column:
            st.markdown(f"#### {title}")
            st.write(description)


def render_image_page(recognize: bool = False) -> None:
    title = "Face Recognition" if recognize else "Image Face Detection"
    st.title(title)
    st.caption(
        "Upload a JPG, PNG, or WEBP image. Files are processed locally and "
        "discarded after processing."
    )
    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="recognition_image_upload" if recognize else "image_upload",
    )
    if recognize:
        threshold = st.slider(
            "Minimum cosine similarity",
            min_value=0.20,
            max_value=0.80,
            value=0.363,
            step=0.01,
            help="A higher value is stricter. Similarity is not a probability.",
            key="image_similarity_threshold",
        )
    else:
        threshold = 0.363

    if uploaded is None or not st.button(
        "Recognize faces" if recognize else "Detect faces",
        type="primary",
        use_container_width=True,
    ):
        return

    try:
        detector = get_detector()
        recognizer = get_recognizer() if recognize else None
        image = detector.load_uploaded_image(uploaded)
        faces = detector.detect_faces(image)
        matches = (
            recognizer.recognize_faces(image, faces, threshold)
            if recognizer is not None
            else None
        )
        labels = (
            [
                f"{match.name} ({match.similarity:.2f})"
                if match.name != "Unknown Person"
                else match.name
                for match in matches
            ]
            if matches is not None
            else None
        )
        annotated = detector.draw_results(image, faces, labels)
        original_column, processed_column = st.columns(2)
        original_column.image(image, caption="Original", use_container_width=True)
        processed_column.image(
            annotated,
            caption=f"Processed · {len(faces)} face(s)",
            use_container_width=True,
        )
        if faces:
            st.success(f"Detected {len(faces)} face(s).")
            for index, face in enumerate(faces, start=1):
                result = f"Face {index}: detection confidence {face.confidence:.1%}"
                if matches is not None:
                    result += (
                        f" · {matches[index - 1].name}"
                        f" (similarity {matches[index - 1].similarity:.3f})"
                    )
                st.write(result)
        else:
            st.info("No faces were detected in this image.")

        image_bytes = detector.encode_png(annotated)
        st.download_button(
            "Download processed image",
            data=image_bytes,
            file_name=f"{Path(uploaded.name).stem}_faces.png",
            mime="image/png",
            use_container_width=True,
        )
        st.session_state.setdefault("detection_results", [])
        st.session_state["detection_results"].insert(
            0,
            {
                "kind": "Image recognition" if recognize else "Image detection",
                "name": uploaded.name,
                "summary": f"{len(faces)} face(s) detected",
                "preview": image_bytes,
            },
        )
        del st.session_state["detection_results"][20:]
    except (ValueError, RuntimeError, OSError) as error:
        if "model" in str(error).lower() or "onnx" in str(error).lower():
            show_model_error(error)
        else:
            st.error(str(error))
    except Exception as error:
        st.error(f"Could not process this image: {error}")


def render_video_page() -> None:
    st.title("Video Face Detection")
    st.caption(
        "Supported formats: MP4, MOV, AVI, and MKV. Output is encoded as MP4."
    )
    uploaded = st.file_uploader(
        "Choose a video",
        type=["mp4", "mov", "avi", "mkv"],
        key="video_upload",
    )
    recognize = st.checkbox(
        "Also recognize registered people",
        help="Requires registered face samples. Unmatched faces are labeled Unknown Person.",
    )
    threshold = st.slider(
        "Minimum cosine similarity",
        min_value=0.20,
        max_value=0.80,
        value=0.363,
        step=0.01,
        disabled=not recognize,
        key="video_similarity_threshold",
    )
    if uploaded is None or not st.button(
        "Process video", type="primary", use_container_width=True
    ):
        return

    input_path: Path | None = None
    try:
        detector = get_detector()
        recognizer = get_recognizer() if recognize else None
        input_path = OUTPUT_DIR / f"upload_{uuid.uuid4().hex}{Path(uploaded.name).suffix}"
        input_path.write_bytes(uploaded.getvalue())
        progress = st.progress(0.0, text="Preparing video…")
        result = process_video(
            input_path,
            OUTPUT_DIR / f"processed_{uuid.uuid4().hex}.mp4",
            detector,
            recognizer,
            threshold,
            progress_callback=lambda value: progress.progress(
                min(max(value, 0.0), 1.0), text="Processing video frames…"
            ),
        )
        progress.empty()
        st.session_state["latest_video_result"] = {
            "path": str(result.output_path),
            "frames": result.frames_processed,
            "detections": result.total_detections,
            "max_faces": result.max_faces_in_frame,
            "fps": result.fps,
            "recognition": recognize,
            "name": uploaded.name,
        }
        st.success(
            f"Processed {result.frames_processed} frames · "
            f"{result.total_detections} face detection(s) across the video."
        )
        metric_columns = st.columns(3)
        metric_columns[0].metric("Frames processed", result.frames_processed)
        metric_columns[1].metric("Total face detections", result.total_detections)
        metric_columns[2].metric("Max faces in one frame", result.max_faces_in_frame)
        st.video(str(result.output_path))
        st.download_button(
            "Download processed video",
            data=result.output_path.read_bytes(),
            file_name=f"{Path(uploaded.name).stem}_faces.mp4",
            mime="video/mp4",
            use_container_width=True,
        )
        st.session_state.setdefault("detection_results", [])
        st.session_state["detection_results"].insert(
            0,
            {
                "kind": "Video recognition" if recognize else "Video detection",
                "name": uploaded.name,
                "summary": (
                    f"{result.total_detections} detection(s), "
                    f"{result.frames_processed} frame(s)"
                ),
                "preview": None,
            },
        )
        del st.session_state["detection_results"][20:]
    except (ValueError, RuntimeError, OSError) as error:
        if "model" in str(error).lower() or "onnx" in str(error).lower():
            show_model_error(error)
        else:
            st.error(str(error))
    except Exception as error:
        st.error(f"Could not process this video: {error}")
    finally:
        if input_path is not None:
            input_path.unlink(missing_ok=True)


def render_registration_page() -> None:
    st.title("Register a Person")
    st.caption(
        "Enrollment requires the person's permission. Upload one clear image per "
        "file, with exactly one visible face."
    )
    with st.form("register_person_form"):
        name = st.text_input("Person's name", max_chars=80)
        consent = st.checkbox(
            "I confirm this person has given permission for local face recognition."
        )
        files = st.file_uploader(
            "Reference images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="registration_files",
        )
        submitted = st.form_submit_button(
            "Register and save embeddings",
            type="primary",
            use_container_width=True,
        )
    if submitted:
        if not consent:
            st.error("Consent confirmation is required before registration.")
        elif not name.strip():
            st.error("Enter a name before registering.")
        elif not files:
            st.error("Upload at least one reference image.")
        else:
            try:
                detector = get_detector()
                recognizer = get_recognizer()
                images = [detector.load_uploaded_image(file) for file in files]
                embeddings = []
                for file, image in zip(files, images):
                    detections = detector.detect_faces(image)
                    if len(detections) != 1:
                        raise ValueError(
                            f"{file.name}: expected exactly one face, "
                            f"found {len(detections)}."
                        )
                    embeddings.append(recognizer.extract_embedding(image, detections[0]))
                saved = recognizer.register_embeddings(
                    name.strip(), embeddings, consent_confirmed=consent
                )
                st.success(
                    f"Registered {name.strip()} with {saved} face embedding(s). "
                    "Original reference images were not retained."
                )
                st.rerun()
            except (ValueError, RuntimeError, OSError) as error:
                if "model" in str(error).lower() or "onnx" in str(error).lower():
                    show_model_error(error)
                else:
                    st.error(str(error))
            except Exception as error:
                st.error(f"Registration failed: {error}")

    names = database.registered_names()
    st.subheader("Manage registered data")
    if not names:
        st.info("No people are registered.")
        return
    for index, person in enumerate(names):
        left, right = st.columns([4, 1])
        left.write(person)
        if right.button("Delete", key=f"delete_{index}_{person}"):
            database.delete_identity(person)
            st.success(f"Deleted the local face data for {person}.")
            st.rerun()
    if st.button("Delete all registered face data", type="secondary"):
        database.delete_all()
        st.success("All registered names and embeddings were deleted.")
        st.rerun()


def render_results_page() -> None:
    st.title("Detection Results")
    results = st.session_state.get("detection_results", [])
    if not results:
        st.info("Process an image or video to see recent results here.")
        return
    for result in results:
        with st.container(border=True):
            st.markdown(f"**{result['kind']}** · {result['name']}")
            st.write(result["summary"])
            if result["preview"]:
                st.image(result["preview"], use_container_width=True)
    video_result = st.session_state.get("latest_video_result")
    if video_result and Path(video_result["path"]).is_file():
        st.subheader("Latest processed video")
        st.video(video_result["path"])


def render_about() -> None:
    st.title("About FaceLab")
    st.write(
        "FaceLab is a local Streamlit application for face detection and "
        "consent-based recognition. YuNet detects faces and provides detection "
        "scores; SFace maps aligned faces to 128-dimensional embeddings. Matching "
        "uses cosine similarity against the local registry."
    )
    st.subheader("Important limitations")
    st.markdown(
        "- Detection confidence and embedding similarity are different scores.\n"
        "- Similarity is not a calibrated probability; the threshold needs careful "
        "validation for your data.\n"
        "- Lighting, pose, image quality, and training examples affect performance.\n"
        "- Do not use this educational tool for surveillance, access control, "
        "employment, law enforcement, or other high-impact decisions.\n"
        "- Enrollment is consent-gated. Stored embeddings are biometric data; "
        "protect the local database and delete it when no longer needed."
    )


with st.sidebar:
    st.markdown("## ◉ FaceLab")
    page = st.radio(
        "Navigate",
        [
            "Home",
            "Image Face Detection",
            "Video Face Detection",
            "Register a Person",
            "Face Recognition",
            "Detection Results",
            "About Project",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Local processing · consent-based · OpenCV YuNet + SFace")

if page == "Home":
    render_home()
elif page == "Image Face Detection":
    render_image_page()
elif page == "Video Face Detection":
    render_video_page()
elif page == "Register a Person":
    render_registration_page()
elif page == "Face Recognition":
    render_image_page(recognize=True)
elif page == "Detection Results":
    render_results_page()
else:
    render_about()
