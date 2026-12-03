Handwritten Character Recognition with CNNs

Recognizing handwritten digits (MNIST) and handwritten letters (EMNIST) with convolutional neural networks.

| Dataset | Classes | Test images | Test accuracy |
|---|---|---|---|
| MNIST (digits 0-9) | 10 | 10,000 | **99.17%** |
| EMNIST Letters (A-Z) | 26 | 20,720 | **93.77%** |

1. Problem
Identify handwritten characters from 28 x 28 grayscale images. The project has two parts: digits with MNIST, then letters with EMNIST, so that it covers both characters and alphabets.

2. Datasets

**MNIST**
- 60,000 training and 10,000 test images, each 28 x 28
- 10 classes (digits 0-9), roughly balanced (5,421 to 6,742 training images per digit)

EMNIST Letters (loaded with `tensorflow_datasets`)
- 88,800 training and 14,800 test images in the downloaded version, 26 classes (A-Z)
- Upper and lower case are merged into one class per letter, so class `G` contains both "G" and "g"
- Images are stored transposed, so they are transposed back before training
- **The downloaded test split contained only the letters A to S**, so evaluating on it would have left seven letters untested. All 103,600 images were combined and re-split with a stratified 80/20 split (`random_state=42`): **82,880 training and 20,720 test images, with all 26 letters in both**.
- Because of this re-split, the accuracy here cannot be compared directly with published EMNIST scores.

3. Image Processing
1. Pixel values scaled from 0-255 to 0-1
2. Images reshaped to 28 x 28 x 1 (one grayscale channel)
3. EMNIST images transposed so the letters are upright
4. Labels shifted from 1-26 to 0-25

4. Model
Both models use the same design, with a larger dense layer and more outputs for letters.

```
Input 28x28x1
-> Conv2D(32, 3x3, ReLU) -> MaxPooling
-> Conv2D(64, 3x3, ReLU) -> MaxPooling
-> Flatten -> Dropout(0.4)
-> Dense(128 or 256, ReLU) -> Dropout(0.3)
-> Dense(10 or 26, Softmax)
```

- MNIST model: about 225 thousand parameters. EMNIST model: about 435 thousand parameters.
- Optimizer Adam, loss sparse categorical cross-entropy, batch size 128
- 10% of the training data held out for validation
- Early stopping on validation loss (patience 3, best weights restored)
- Random seed 42

5. Results

MNIST digits
- **Test accuracy: 99.17%** (83 mistakes out of 10,000)
- Precision is at least 0.986 and recall at least 0.982 for every digit
- Training stopped at epoch 9, and the weights from epoch 6 (lowest validation loss) were restored
- Most common mistakes: 9 read as 4 (6 times), 2 and 7 swapped (5 times each way), 5 read as 3 (5 times)

![MNIST learning curves](images/mnist_curves.png)
![MNIST confusion matrix](images/mnist_confusion_matrix.png)

EMNIST letters
- **Test accuracy: 93.77%** (1,290 mistakes out of 20,720)
- Macro-average precision, recall and F1: 0.939
- Training ran all 15 epochs. At the end, training accuracy was 94.1% and validation accuracy 94.2%, so there is no sign of overfitting.
- 19 of 26 letters reach an F1 of 0.95 or higher

| Strongest letters | F1 | Weakest letters | F1 |
|---|---|---|---|
| M, Z | 0.985 | I, L | 0.739 |
| S | 0.984 | G | 0.851 |
| P | 0.981 | Q | 0.874 |

| Most common mistake (true -> predicted) | Count |
|---|---|
| L -> I | 210 |
| I -> L | 189 |
| G -> Q | 96 |
| Q -> G | 64 |
| V -> U | 31 |

![EMNIST learning curves](images/emnist_curves.png)
![EMNIST confusion matrix](images/emnist_confusion_matrix.png)
![Misclassified letters](images/emnist_misclassified.png)

6. Key Takeaways
- A small CNN reaches 99.17% on digits and 93.77% on letters.
- Letters are harder than digits because many letters look alike and because EMNIST merges upper and lower case. A plain vertical stroke can be a capital I or a lowercase l, which likely explains why I and L are confused so often. The confusions between L and I alone make up about 31% of all letter mistakes.
- Many of the misclassified images are messy or ambiguous, even for a person.

7. Development Notes
- A first version of the digit model included BatchNormalization layers. Its validation scores were unstable and test accuracy was only 92.6%, so the layers were removed, which gave the stable 99.17% result.
- A first letter evaluation reported 92.97%, but it used the incomplete test split (letters A to S only). It was discarded, and the data was re-split as described above.

8. Limitations
- The models were trained on EMNIST and MNIST writing styles. Photos of other people's handwriting, different pens or different lighting were not evaluated, and may need extra preprocessing.
- Upper and lower case cannot be told apart, because EMNIST merges them.
- Results come from a single train/test split with one random seed.
- The re-split letter results are not comparable with published EMNIST benchmarks.

9. Future Work
- A drawing or upload app (for example with Streamlit) that predicts a letter from a new image
- Data augmentation (small rotations and shifts) to help with new handwriting styles
- Extending to words or sentences with a CRNN (sequence model)
- Separating upper and lower case using the EMNIST "balanced" or "byclass" splits

10. How to Run
```bash
pip install tensorflow tensorflow-datasets scikit-learn matplotlib numpy
```
Open the notebook in Google Colab, turn on the GPU (**Runtime > Change runtime type > T4 GPU**), and run all cells from top to bottom. The first EMNIST download is about 536 MB. If `tensorflow_datasets` complains about a missing `importlib_resources` module, run `pip install importlib_resources` first.

Tools: Python, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib
