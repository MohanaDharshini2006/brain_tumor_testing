#  Brain Tumor Classification Using MRI

An AI-powered web application for classifying brain tumors from MRI images using a deep learning model based on **ResNet-18**. The system provides real-time predictions and incorporates **Explainable AI (XAI)** techniques such as **Grad-CAM** and **LIME** to improve the interpretability of model predictions.

> **Note:** This project is intended for educational and research purposes and should not be used as a replacement for professional medical diagnosis.

##  Features

*  Brain tumor classification from MRI images
*  ResNet-18 deep learning model
*  Real-time prediction through a Flask web application
*  Grad-CAM visualization for model interpretation
*  LIME-based prediction explanations
*  User-friendly web interface
*  Explainable AI for improved transparency

##  Technologies Used

### Machine Learning

* Python
* PyTorch
* ResNet-18
* Computer Vision
* Deep Learning

### Explainable AI

* Grad-CAM
* LIME

### Backend

* Flask

### Frontend

* HTML
* CSS
* JavaScript

##  System Architecture

```text
                 ┌─────────────────────┐
                 │      User           │
                 │  Upload MRI Image   │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │   Flask Web Server  │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Image Preprocessing │
                 │ Resize / Normalize  │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │     ResNet-18       │
                 │  Classification     │
                 └──────────┬──────────┘
                            │
                   ┌────────┴────────┐
                   ▼                 ▼
          ┌────────────────┐  ┌────────────────┐
          │   Prediction   │  │ Explainability │
          │  Tumor Class   │  │ Grad-CAM/LIME  │
          └────────┬───────┘  └────────┬───────┘
                   │                   │
                   └─────────┬─────────┘
                             ▼
                   ┌────────────────────┐
                   │   Result Display   │
                   └────────────────────┘
```

##  Model

The project uses **ResNet-18**, a convolutional neural network architecture with residual connections.

ResNet-18 was selected because it provides a good balance between:

* Classification performance
* Computational efficiency
* Training speed
* Model complexity

The final classification layer is adapted to the number of tumor classes in the dataset.

##  Explainable AI

### Grad-CAM

**Gradient-weighted Class Activation Mapping (Grad-CAM)** generates a heatmap showing the regions of the MRI image that contributed to the model's prediction.

This helps answer:

> "Which part of the MRI image influenced the model's decision?"

### LIME

**Local Interpretable Model-agnostic Explanations (LIME)** provides an explanation for an individual prediction by analyzing how changes to different parts of the input affect the model's output.

Using both techniques provides additional insight into the model's predictions instead of displaying only the predicted class.

##  Workflow

```text
MRI Image
    ↓
Image Preprocessing
    ↓
Resize & Normalize
    ↓
Convert to Tensor
    ↓
ResNet-18
    ↓
Prediction
    ↓
┌───────────────┬────────────────┐
│               │                │
▼               ▼                ▼
Class        Grad-CAM           LIME
Prediction   Heatmap            Explanation
│               │                │
└───────────────┴────────────────┘
                ↓
          Result to User
```



> Update the folder names above if your actual repository structure is different.

##  Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd brain_tumor_app
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask application

```bash
python app.py
```

The application will normally be available at:

```text
http://127.0.0.1:5000/
```

##  Prediction Process

1. User uploads an MRI image.
2. Flask receives the image.
3. The image is preprocessed.
4. The processed image is passed to the ResNet-18 model.
5. The model predicts the tumor class.
6. Grad-CAM generates a visual heatmap.
7. LIME generates an interpretable explanation.
8. The results are displayed through the web interface.

##  Model Evaluation

The model can be evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

These metrics help determine how effectively the model distinguishes between different tumor classes.

##  Objective

The main objective of this project is to demonstrate how deep learning can be combined with Explainable AI to develop an interpretable brain MRI classification system.

Rather than providing only a prediction, the system attempts to show **why the model made that prediction**, improving transparency and making the system more suitable for research and educational applications.

##  Future Enhancements

* Improve classification performance with larger datasets
* Add additional tumor categories
* Improve Grad-CAM and LIME visualizations
* Add model confidence scores
* Deploy the application on a cloud platform
* Add additional medical imaging preprocessing techniques
* Evaluate the model on diverse external datasets

##  Disclaimer

This project is developed for **educational and research purposes only**. The predictions generated by the system should not be considered a medical diagnosis. Clinical decisions should always be made by qualified healthcare professionals.

##  Author

**Mohana Dharshini T**

AI & Data Science Student

### Skills Demonstrated

`Python` `PyTorch` `ResNet-18` `Deep Learning` `Computer Vision` `Flask` `Grad-CAM` `LIME` `Explainable AI`
