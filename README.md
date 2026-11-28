# Advanced Face Recognition with Embeddings

A face recognition pipeline built using `face_recognition` (dlib) and 128-dimensional face embeddings. The system enrolls known identities, compares faces using Euclidean distance, and classifies faces as known or unknown based on a configurable matching threshold.

This project explores face detection, embedding-based matching, threshold sensitivity, error analysis, and evaluation on both small and larger test sets.

## Overview

The pipeline:

- Detects faces in images using the `face_recognition` library.
- Selects the largest detected face when multiple faces are present.
- Converts detected faces into 128-dimensional embeddings.
- Compares embeddings using Euclidean distance.
- Identifies the closest enrolled identity or labels a face as `unknown`.
- Evaluates how different matching thresholds affect recognition performance.
- Visualizes embeddings and analyses false accepts and false rejects.

## Pipeline

```text
Input Image
    ↓
Face Detection
    ↓
Largest Face Selection
    ↓
128-D Face Embedding
    ↓
Euclidean Distance Comparison
    ↓
Threshold-Based Decision
    ↓
Known Identity / Unknown
```

## Dataset & Experiments

### 1. Small-Scale Evaluation

A subset of the Labeled Faces in the Wild (LFW) dataset was used to evaluate the initial recognition pipeline.

| Parameter | Value |
|---|---:|
| Dataset | LFW |
| Individuals in subset | 7 |
| Images in subset | 1,288 |
| Enrolled identities | 5 |
| Enrollment images per identity | 1 |
| Test images | 140 |
| Known test images | 100 |
| Unknown test images | 40 |
| Unknown identities | 2 |
| Image resizing | 500 px width |

#### Threshold comparison

| Threshold | Accuracy | False Accepts | False Rejects | Wrong Person | No Face |
|---|---:|---:|---:|---:|---:|
| 0.6 | 99.3% (139/140) | 1 | 0 | 0 | 0 |
| 0.5 | 96.4% (135/140) | 0 | 5 | 0 | 0 |

At a threshold of 0.6, the system correctly classified 139 out of 140 test images. Lowering the threshold to 0.5 eliminated false accepts in this test but increased false rejects.

### Face Detection

![Face Detection](results/face_detection.png)

### Recognition Results

![Recognition Results](results/recognition_results.png)

### Threshold Analysis

![Accuracy vs Threshold](results/graph.png)

---

### 2. Larger-Scale Evaluation

To investigate whether the default threshold generalizes to a larger test, the pipeline was evaluated on a dataset containing 30 enrolled identities and a considerably larger set of unknown identities.

| Parameter | Value |
|---|---:|
| Enrolled identities | 30 |
| Enrollment images per identity | 1 |
| Test images | 620 |
| Known test images | 300 |
| Unknown test images | 320 |
| Unknown identities | 32 |

#### Threshold comparison

| Threshold | Accuracy | False Accepts | False Rejects | Wrong Person |
|---|---:|---:|---:|---:|
| 0.6 | 91.0% (564/620) | 53 | 1 | 2 |
| 0.56 | 97.3% (603/620) | 8 | 7 | 2 |
| 0.5 | 90.2% (559/620) | 0 | 61 | 0 |

#### Threshold trade-off

The default threshold of 0.6 produced 53 false accepts among 320 unknown test images. This indicates that a threshold performing well on a smaller test may not generalize equally well when more unknown identities are introduced.

A threshold of 0.56 produced a more balanced trade-off in this evaluation:

- False accept rate: 2.5% (8/320 unknown images)
- False reject rate: 2.3% (7/300 known images)
- Accuracy: 97.3% (603/620)

The threshold of 0.56 was selected based on this test set and is not an independently validated optimal threshold.

![Threshold Analysis on Larger Test](results/threshold_analysis.png)

### Distance Distribution

![Embedding Distance Distribution](results/distance_distribution.png)

The distance distribution visualizes how embedding distances differ between same-person and different-person comparisons and how matching thresholds influence classification.

---

## Embedding Visualizations

### t-SNE Projection

The 128-dimensional face embeddings are projected into two dimensions using t-SNE to visualize how the embeddings cluster across identities.

![Embedding Visualization](results/embedding_visualisation.png)

### Embedding Comparison

![Embedding Comparison](results/embedding_comparison.png)

### Enrolled Faces

![Known Faces](results/known_faces.png)

---

## Error Analysis

The evaluation highlights the importance of threshold selection and face selection during detection.

- Multiple faces in an image can affect recognition if the wrong face is selected.
- Selecting the largest detected face helped address an earlier multi-face selection issue.
- Unknown identities can still be incorrectly matched to enrolled identities.
- A stricter threshold reduces false accepts but may increase false rejects.
- Performance on a small test set may not represent performance on a larger and more diverse dataset.

### Mistakes at Threshold 0.6

![Mistakes at Threshold 0.6](results/mistake_at_threshold_0.6.png)

### Earlier Multi-Face Mistakes

![Earlier Mistakes](results/earlier_mistakes_at_threshold_0.6.png)

---

## Limitations

- The threshold of 0.56 was selected using the same test set on which it was evaluated, so its performance may be optimistic.
- The dataset primarily contains relatively constrained face images and may not represent real-world conditions.
- The embedding model is pretrained and was not trained or fine-tuned as part of this project.
- The system does not include liveness detection or anti-spoofing.
- Recognition performance may vary with lighting, pose, image quality, and multiple faces.

## Future Work

- Threshold selection using a separate validation set.
- Independent evaluation on unseen identities.
- Testing with more diverse facial poses, lighting, and image conditions.
- Real-time recognition through a webcam.
- Liveness detection and anti-spoofing.
- Comparison with alternative embedding models.

## Tech Stack

- Python
- face_recognition
- dlib
- OpenCV
- NumPy
- Matplotlib
- scikit-learn
- Jupyter Notebook
- Google Colab

## How to Run

1. Clone the repository.
2. Install the dependencies.
3. Open the notebook in Google Colab or a compatible Jupyter environment.
4. Run the notebook cells sequentially.

```bash
git clone https://github.com/shruti18sk/Advanced-Face-Recognition.git
cd Advanced-Face-Recognition
pip install -r requirements.txt
```

Open the notebook and execute the cells from top to bottom. The notebook includes dataset downloading and setup steps.

---

This project explores embedding-based face recognition through experimentation, threshold analysis, and error inspection rather than relying on a single accuracy metric.
