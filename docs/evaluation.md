# Experimental Evaluation

## 1. Dataset

| Split | Number of images | Ratio |
|---|---:|---:|
| Training | 704 | 70.05% |
| Validation | 200 | 19.90% |
| Testing | 101 | 10.05% |
| Total | 1005 | 100% |

Dataset integrity was checked using an automated validation script. No byte-identical duplicate groups or cross-split duplicate groups were detected using SHA-256.

Near-duplicate images have not been evaluated.

## 2. Experimental Environment

- Operating system: Windows
- Python: 3.12.10
- Ultralytics: 8.4.219
- PyTorch: 2.15.0+cpu
- Device: CPU
- Model: YOLO11n

## 3. Detection Results

| Metric | Validation | Independent Test |
|---|---:|---:|
| Precision | Approximately 100% | Pending |
| Recall | Approximately 100% | Pending |
| mAP@50 | Approximately 100% | Pending |
| mAP@50:95 | 77.4% | Pending |

Validation results were obtained from the existing training notebook.

## 4. OCR Evaluation Metrics

The project implements two text evaluation metrics:

- Character Error Rate (CER)
- Exact Match Accuracy

The metric implementations have been verified using synthetic text samples and automated unit tests.

Actual OCR accuracy has not yet been established.

## 5. Software Testing

- Total unit tests: 22
- Passed: 22
- Failed: 0
- Continuous integration: GitHub Actions

## 6. Limitations

- Independent model evaluation is pending.
- Near-duplicate dataset samples have not been examined.
- OCR metrics have only been verified using synthetic text.
- Detection metrics do not represent end-to-end recognition accuracy.
- Experiments should use authorized or synthetic data in a controlled environment.