# Face Recognition Using Machine Learning

An academic project developed during my Erasmus exchange at Gdańsk University of Technology.

The project compares machine learning algorithms and feature extraction techniques for face recognition using the Famous48 dataset.

## Dataset

- 6,835 face images
- 48 classes
- Image resolution: 24 × 24 pixels
- Training and test split: 80% / 20%

## Feature Extraction Methods

- Raw Pixels
- Histogram of Oriented Gradients (HOG)
- Local Binary Patterns (LBP)

## Machine Learning Models

- Decision Tree
- Random Forest
- Artificial Neural Network (MLP)

## Experimental Results

| Model | Raw Pixels | HOG | LBP |
|---|---:|---:|---:|
| Decision Tree | 25.3% | 13.8% | 5.0% |
| Random Forest | 67.3% | 44.1% | 7.4% |
| ANN | 83.2% | 70.1% | 11.0% |

The ANN model using raw pixel features achieved the highest accuracy in the original experiments.

## Model Comparison

![Model Comparison](model_comparison.webp)

## Prediction Examples

![Face Predictions](face_predictions.webp)

## Technologies Used

- Python
- NumPy
- Scikit-learn
- Scikit-image
- Matplotlib

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python face_recognition.py
```

## Future Improvements

- Fit preprocessing transformations only on training data
- Hyperparameter optimization
- Convolutional Neural Network (CNN) implementation


## Author

**Sinem Aktaş**

[GitHub Profile](https://github.com/asinemaktas)
