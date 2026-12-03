# TIHI-804903

**Mentor:** Dr Sushopti Gawade\
**College:** Vidyalankar Institute of Technology, Mumbai

**Students:** 1. Jay Keluskar 2. Kedar Sawant

## DATASETS, EXPERIMENTAL RESULTS & MEDIA

All datasets, processed data, model checkpoints, training visualizations, evaluation outputs, and video inference results generated throughout the project are organized in the following Google Drive folder.

**[Open Project Datasets & Training Results — Google Drive](https://drive.google.com/drive/folders/1G-QHxYwqQloESivH13mVnO2MtdNoaZ19?usp=sharing)**

## PHASES

### 1. Phase -1: ML Fundamentals (Days 1 to 4)

**Phase objective:** Build a foundation in machine learning concepts,
mathematical operations, data preparation, regression models, and
optimization.

#### Day 1 -- Foundations of ML & Math Essentials

**Task:** Fetch a crop-yield-versus-rainfall dataset, perform an 80:20
train-test split using pure NumPy, and calculate mean, variance, and
standard deviation.

**Methodology and work completed:** 1. Selected a crop-yield dataset
containing annual rainfall and crop-yield information. 2. Loaded the CSV
dataset into a Pandas DataFrame and inspected its dimensions, columns,
and sample records. 3. Selected `Annual_Rainfall` as the input feature
(X) and `Yield` as the target variable (y). 4. Checked for invalid
numeric values and removed observations containing non-finite values. 5.
Used NumPy to shuffle sample indices and divide the data into 80%
training data and 20% testing data. 6. Calculated the mean, variance,
and standard deviation for the training-set rainfall and yield values
using NumPy. 7. Created a scatter plot to examine the relationship
between annual rainfall and crop yield.

**Google Colab notebook:**\
[Open Day 1 -- Foundations of ML & Math
Essentials](https://colab.research.google.com/drive/1KHwMREO-WmNnfcgA9A5nQyO7FYCA_NHe?usp=sharing)

#### Day 2 -- Regression Models & Optimization

**Task:** Build Linear Regression from scratch using NumPy, implement a
manual Gradient Descent loop, track Mean Squared Error (MSE), and plot
the loss curve using Matplotlib.

**Methodology and work completed:** 1. Continued with the same dataset
and the 80:20 training/testing split prepared on Day 1. 2. Standardized
the rainfall input using the training-set mean and standard deviation.
3. Defined the Linear Regression equation as `y_pred = w*x + b`,
initializing the weight and bias. 4. Implemented Gradient Descent
manually using NumPy. In each epoch, the model generated predictions,
calculated the error and MSE, computed gradients for the weight and
bias, and updated the parameters. 5. Recorded the MSE at every epoch and
plotted the training loss curve using Matplotlib to observe convergence.
6. Generated predictions for the test set and evaluated the model using
test MSE, RMSE, and MAE. 7. Plotted actual versus predicted crop-yield
values and compared the model against a mean-prediction baseline.

**Observation:** The Gradient Descent implementation converged. The
single-feature rainfall model achieved an improvement of approximately
0.0836% over the mean-prediction baseline on the test set. This
indicates that rainfall alone has limited predictive power for this
dataset, even though the regression and optimization implementation ran
successfully.

**Google Colab notebook:**\
[Open Day 2 -- Regression Models &
Optimization](https://colab.research.google.com/drive/1HGVWZYVEHVGtoGw50TWS0g_vF2Lm18u5?usp=sharing)

### Day 3 -- Classification Fundamentals
Task: Train an sklearn LogisticRegression model to perform binary classification and evaluate the predictions using a confusion matrix and ROC-AUC score.

**Methodology and work completed**: 1. Loaded the Crop_recommendation.csv dataset containing soil metrics (Nitrogen, Phosphorus, Potassium, pH) and weather conditions (temperature, humidity, rainfall). 2. Transformed the dataset's multi-class label into a binary target variable (is_rice), assigning 1 for optimal rice conditions and 0 for all other crops. 3. Separated the input features (X) from the binary target variable (y). 4. Divided the dataset into an 80% training set and a 20% testing set using a fixed random state for reproducibility. 5. Applied StandardScaler to standardize the feature values, ensuring metrics with larger ranges (like rainfall) did not disproportionately influence the model over metrics with smaller ranges (like pH). 6. Initialized and trained a Logistic Regression model on the scaled training data. 7. Evaluated the model's performance on the unseen test set by generating probability predictions and calculating the Confusion Matrix and ROC-AUC score.

**Observation**: The model achieved an overall accuracy of 97.73% and an ROC-AUC score of 0.9959. The Confusion Matrix (418 True Negatives, 12 True Positives, 7 False Negatives, 3 False Positives) indicates the model is highly effective at distinguishing suitable rice environments from unsuitable ones, maintaining a conservative threshold that minimizes costly false-positive recommendations.

Google Colab notebook:
[Open Day 3 -- Classification Fundamentals](https://colab.research.google.com/drive/1DeV-kwnKFGoRU7QBBlnjT11cfnNgIHRi?usp=sharing)


### Day 4 -- Model Evaluation & Regularization
Task: Add L2 regularization to the regression model and use GridSearchCV to find the best alpha penalty on tabular crop data to prevent overfitting.   

**Methodology and work completed**:Loaded the master yield_df.csv dataset containing aggregated crop yield, weather, and pesticide data.Isolated the target variable (yield) and removed non-predictive tracking columns like the index and year.Applied One-Hot Encoding to convert categorical text variables (like crop names and regions) into numerical features suitable for regression.Divided the dataset into an 80% training set and a 20% testing set.Standardized the feature values using StandardScaler to ensure the L2 penalty would be applied fairly across metrics with wildly different scales.Initialized a Ridge regression model and defined a parameter grid of candidate alpha values ([0.01, 0.1, 1, 10, 100]).   Executed GridSearchCV with 5-fold cross-validation (cv=5) exclusively on the training data to isolate the optimal hyperparameter without exposing the final test set.   

**Observation**: The GridSearch cross-validation successfully identified 10 as the optimal alpha penalty level. When evaluated on the unseen test data, the finalized model achieved an R-squared score of 0.7493, indicating that the model explains approximately 75% of the variance in crop yield. The Mean Squared Error (MSE) stabilized at 1,818,133,553.04, demonstrating that the L2 regularization effectively balanced the feature weights and mitigated overfitting.

Google Colab notebook:[Open Day 4 -- Model Evaluation & Regularization](https://colab.research.google.com/drive/1IceI8NOJ2CMIAH19hnUNVgVd8F1bU3GX?usp=sharing)

### 2. Phase -2 : Deep Learning and PyTorch 

### Day 5 -- Introduction to PyTorch & Tensors
**Task**: Port the linear regression model to PyTorch by converting data into tensors, moving them to the GPU (cuda), and utilizing Autograd (loss.backward()) to handle gradient calculations.

**Methodology and work completed**: Extracted the single-variable rainfall and crop yield columns from the master dataset and applied StandardScaler to normalize the values for neural network optimization.
Initialized a PyTorch environment and verified the active assignment of the hardware accelerator (T4 GPU).
Converted the scaled NumPy arrays into PyTorch Tensors and transferred them to the cuda device to enable parallel processing.
Initialized weight (w) and bias (b) tensors, explicitly setting requires_grad=True to command PyTorch to actively track all mathematical operations applied to the parameters.
Constructed a training loop replacing manual gradient calculus with PyTorch's Autograd engine (loss.backward()).
Updated the model parameters within a torch.no_grad() block to prevent the engine from tracking the updates, and cleared the gradients (zero_()) at the conclusion of each epoch.

**Observation**: The PyTorch Autograd implementation successfully executed on the GPU. The Mean Squared Error (Loss) initialized at 1.0000 and the model's weight parameter converged almost immediately at 0.0010. This mathematically confirms the Day 2 observation: because the standardized data has a variance of 1.0, and rainfall alone lacks a strong linear correlation with yield in this dataset, the Autograd engine correctly determined that a near-zero weight minimizes the error, proving the automated gradient system functions correctly on real-world inputs.

Google Colab notebook:
[Open Day 5 -- Introduction to PyTorch & Tensors](https://colab.research.google.com/drive/1isI-z3ZOhCCJ6AvF5w0_3WljOA4BVhYM?usp=sharing)


### Day 6 -- Multi-Layer Perceptrons (MLPs)
**Task**: Build a PyTorch nn. Module with two hidden layers to classify soil types and track accuracy.   

**Methodology and work completed**: Simulated 1,000 samples of 5-feature tabular soil data and 4-class target labels using NumPy, as per the bootcamp instructions. Converted the synthetic arrays to PyTorch Tensors and pushed them to the T4 GPU (cuda) for accelerated processing.
Constructed a PyTorch nn.
Sequential neural network featuring two hidden layers (32 nodes and 16 nodes) connected by non-linear ReLU activations to learn curved data boundaries.  
Implemented nn.CrossEntropyLoss, passing raw network scores directly to the function so it could internally apply Softmax and compute the multi-class categorization error.   
Optimized the network using the Adam optimizer (lr=0.01) over 100 epochs, actively tracking loss reduction and prediction accuracy.

**Observation**: The Multi-Layer Perceptron architecture executed flawlessly on the GPU. Because the dataset was comprised of purely random simulated numbers, the theoretical baseline accuracy for 4 classes was 25%. The model initialized at 25.70% and successfully optimized its weights to reach 38.90% by Epoch 100. This confirms that the backpropagation loop, hidden layers, and loss functions are mathematically sound, while highlighting that an MLP cannot extract meaningful predictive patterns from purely random noise.

Google Colab notebook:
[Open Day 6 -- Multi-Layer Perceptrons (MLPs)](https://colab.research.google.com/drive/1tCk4xWpmWDzsJL1O07-Dryqf2KdPefNc?usp=sharing)


### Day 7 -- Advanced Training Techniques
**Task**: Enhance the MLP architecture with Batch Normalization and Dropout, and evaluate model generalization by explicitly toggling between training and evaluation modes.   

**Methodology and work completed**: Simulated tabular soil datasets utilizing NumPy, explicitly partitioning the data into a 1000-sample training set and a 200-sample validation set to evaluate out-of-sample generalization.
Constructed an advanced PyTorch nn.Sequential architecture by integrating nn.BatchNorm1d to normalize layer inputs and stabilize the learning process.   Applied nn.
Dropout(0.3) after each non-linear activation to randomly deactivate 30% of neurons during each forward pass, actively mitigating feature co-adaptation and overfitting.   
Configured the Adam optimizer with a learning rate of 1e-3 (0.001).   
Implemented a bifurcated training loop, explicitly activating net.train() for gradient updates and switching to net.eval() paired with torch.no_grad() to compute unbiased validation metrics without Dropout interference.   

**Observation**: The regularization techniques successfully prevented the neural network from memorizing random statistical noise. While the unregularized Day 6 model overfit to reach 38.9% accuracy, the Day 7 architecture correctly identified the lack of correlative patterns in the synthetic data, maintaining a stable validation accuracy near the 25% baseline for 4-class classification. The train and validation loss curves remained tightly coupled (1.4136 vs 1.4092 at Epoch 50), mathematically proving that the Dropout and BatchNorm implementations successfully enforce generalization over memorization.

**Google Colab notebook**:
[Open Day 7 -- Advanced Training Techniques](https://colab.research.google.com/drive/1GCuV0BxwQMNOozk5tFuBcspfs2oP2uqS?usp=sharing)


### Day 8 -- PyTorch Data Pipelines
**Task**: Write a custom PyTorch Dataset for tabular farm data, wrap it in a DataLoader to yield batches of 32, and verify the batch structures to enable memory-efficient training.

**Methodology and work completed**: Loaded the Kaggle Crop Recommendation dataset containing 7 continuous soil and weather features alongside multi-class crop labels.
Encoded the categorical crop labels into integer tensors to satisfy PyTorch's CrossEntropyLoss requirements.
Divided the dataset into training and testing partitions prior to normalization. Fitted the StandardScaler exclusively on the training data and transformed the test data to strictly prevent data leakage.
Engineered a custom FarmDS class inheriting from torch.utils.data.Dataset, implementing __len__ to define total dataset size and __getitem__ to fetch individual scaled feature and label tensor pairs directly from the T4 GPU (cuda).
Initialized a DataLoader configured with batch_size=32 and shuffle=True to automatically randomize the data and segment it into manageable computational chunks per epoch.
Executed an enumeration loop over the DataLoader to actively fetch and validate the structural integrity of the generated mini-batches.

**Observation**: The custom data pipeline executed successfully, segmenting the processed dataset into randomized batches. The DataLoader consistently yielded feature tensors of shape [32, 7] and corresponding label tensors of shape [32]. This verifies that the pipeline correctly packages the 7 input metrics and handles the memory allocation properly, ensuring the GPU will not be bottlenecked when processing large-scale agricultural datasets in future phases.

**Google Colab notebook**:
[Open Day 8 -- PyTorch Data Pipelines](https://colab.research.google.com/drive/1ir4HaRuR5eWeyR57uoatGH09qMjXrZK3?usp=sharing)


### 3. Phase 3: CNNs & Crop Disease (Days 9 to 11)

**Phase objective:** Apply Convolutional Neural Networks (CNNs) and deep vision architectures to agricultural image classification. Explore spatial feature extraction, residual learning, transfer learning, and data augmentation for crop disease identification.

#### Day 9 -- Spatial Feature Extraction with CNNs

**Task:** Build a shallow Convolutional Neural Network (CNN) using PyTorch to classify ginger leaf images into healthy and diseased categories.

**Methodology and work completed:**
1. Loaded and organized the Master Ginger Dataset containing healthy and diseased ginger leaf images.
2. Prepared image paths and generated binary labels, assigning 0 to Healthy and 1 to Diseased.
3. Divided the dataset into stratified training, validation, and testing sets using a 70:15:15 split.
4. Applied image preprocessing and augmentation, including resizing to 128 × 128, random horizontal flipping, and random rotation.
5. Implemented a custom PyTorch Dataset and DataLoader for efficient image batching.
6. Designed a shallow CNN architecture using convolutional layers, ReLU activation, MaxPooling, Adaptive Average Pooling, and fully connected layers.
7. Trained the network using BCEWithLogitsLoss and the Adam optimizer.
8. Evaluated the classifier using accuracy, classification report, confusion matrix, and individual image predictions.

**Google Colab notebook:**

[Open Day 9 -- Spatial Feature Extraction with CNNs](https://colab.research.google.com/drive/1i4EuWzqntaIKQexvtInReY5lYhlJskos?usp=sharing)

---

#### Day 10 -- Deep Vision Architectures & ResNet

**Task:** Understand residual learning and implement lightweight ResNet blocks with identity shortcuts, integrating them into the Day 9 CNN classifier.

**Methodology and work completed:**
1. Studied the vanishing gradient problem in deeper neural networks and the motivation behind residual connections.
2. Implemented a residual block using convolutional layers, Batch Normalization, and ReLU activation.
3. Applied identity shortcuts to preserve input information through residual connections using the formulation F(x) + x.
4. Implemented projection shortcuts using 1 × 1 convolutions to handle changes in feature-map dimensions and channel counts.
5. Verified tensor shape compatibility between the residual branch and shortcut connection.
6. Integrated residual blocks into a ResNet-inspired CNN architecture for ginger leaf disease classification.
7. Trained and evaluated the model using training and validation metrics, classification reports, and confusion matrices.

**Google Colab notebook:**

[Open Day 10 -- Deep Vision Architectures & ResNet](https://colab.research.google.com/drive/182Wjeys4ow-Vpyn7kTv69BvYFYXvylrZ?usp=sharing)

---

#### Day 11 -- Transfer Learning & Data Augmentation

**Task:** Implement transfer learning using an ImageNet-pretrained ResNet18 model to classify tomato leaf diseases through a newly configured classification layer and image augmentation.

**Methodology and work completed:**
1. Loaded the Tomato Leaf Disease dataset containing 10 tomato disease and healthy-leaf categories, organized into training and validation directories.
2. Applied PyTorch `transforms.v2` for image preprocessing and augmentation, including RandomResizedCrop, ColorJitter, and RandomHorizontalFlip.
3. Applied ImageNet mean and standard deviation normalization to the input images.
4. Loaded ResNet18 with pretrained ImageNet weights and froze the backbone parameters.
5. Replaced the original fully connected classification layer with a new output layer configured for 10 tomato disease classes.
6. Trained the new classification layer using CrossEntropyLoss and the Adam optimizer on an NVIDIA T4 GPU.
7. Evaluated model performance using training and validation loss, accuracy, classification reports, and confusion matrices.
8. Achieved a best initial validation accuracy of 80.00% over three training epochs.
9. Saved the trained ResNet18 model weights for future inference.

**Observation:** The pretrained ResNet18 model achieved 80.00% validation accuracy during the initial three-epoch training run. The experiment demonstrated how ImageNet feature representations, combined with transfer learning and data augmentation, can be adapted to agricultural image classification with comparatively limited training effort.

**Google Colab notebook:**

[Open Day 11 -- Transfer Learning & Data Augmentation](https://colab.research.google.com/drive/1pR_K-yJAyLR3Ja5v88WuSkmwxXRwIa6i?usp=sharing)

## Day 12 -- Imbalanced Data & Advanced Metrics

**Task**: Address extreme class imbalance in agricultural datasets by implementing dynamically weighted loss functions to prioritize rare-class recall.

**Methodology and work completed**:Simulated a heavily imbalanced PyTorch tensor dataset representing 980 majority-class samples (Healthy Leaves) and 20 minority-class samples (Diseased Leaves).Utilized torch.bincount to dynamically calculate the frequency of each class within the training label distribution.Computed inverse-frequency weights using the standard normalization formula (total_samples / (num_classes * class_count)) to assign a mathematically proportional penalty to each class.Initialized nn.CrossEntropyLoss(weight=w.float().to(dev)), injecting the computed tensor directly into the criterion to override standard uniform loss scaling.Observation: The dynamic weighting logic successfully penalized errors on the minority class. While a standard loss function would allow a neural network to achieve 98% false accuracy by strictly predicting "Healthy," the weighted CrossEntropyLoss assigned a massive 25.0 multiplier to the "Diseased" class errors. This forces the optimization engine to actively map features of the rare crop disease rather than relying on statistical brute force.   
**Google Colab notebook**:[Open Day 12 -- Imbalanced Data & Advanced Metrics]((https://colab.research.google.com/drive/1SXtvWt9VtGllcxrB3ZV_E6CnXOqS2KUm?usp=sharing))



---

### 4. Phase 4: Object Detection & Yield (Days 13 to 15)

**Phase objective:** Understand the fundamentals of object detection in agricultural environments, including bounding box representation, Intersection over Union (IoU), Non-Maximum Suppression (NMS), and one-stage YOLO architectures. Progress from manually simulated detections to pretrained YOLOv8 inference on real agricultural images and videos.

---

#### Day 13 -- Bounding Box Foundations

**Task:** Implement a PyTorch-based Intersection over Union (IoU) function to evaluate the overlap between ground-truth and predicted bounding boxes using manually created apple annotations.

**Methodology and work completed:**
1. Created five manually defined ground-truth apple bounding boxes using the `[x1, y1, x2, y2]` coordinate format.
2. Generated five simulated predicted bounding boxes representing perfect, shifted, partial, and non-overlapping detections.
3. Implemented an IoU calculation function using PyTorch tensors.
4. Calculated intersection width and height using `torch.clamp(min=0)` to prevent negative intersection areas for non-overlapping boxes.
5. Computed intersection area, union area, and the final IoU score for each ground-truth and predicted box pair.
6. Applied an IoU threshold of 0.5 to distinguish successful detections from incorrect predictions.
7. Visualized ground-truth boxes in green and predicted boxes in red using Matplotlib.

**Observation:** The IoU implementation successfully evaluated all five simulated apple detections. The resulting IoU scores were 0.8100, 0.6807, 0.1429, 1.0000, and 0.0000. Three out of five predictions met the 0.5 IoU threshold, resulting in a simulated detection accuracy of 60%.

**Google Colab notebook:**

[Open Day 13 -- Bounding Box Foundations](https://colab.research.google.com/drive/1OkbvldBe-E4_oCVHAndcAYReKqjpfcZa?usp=sharing)

---

#### Day 14 -- One-Stage Object Detectors & Non-Maximum Suppression

**Task:** Implement Non-Maximum Suppression (NMS) from scratch to eliminate redundant overlapping bounding box predictions using confidence scores and IoU thresholds.

**Methodology and work completed:**
1. Created six simulated weed detection bounding boxes with corresponding confidence scores.
2. Reused the IoU calculation from Day 13 to measure the overlap between candidate detections.
3. Implemented the NMS algorithm using confidence-based sorting to prioritize the highest-scoring prediction.
4. Iteratively selected the highest-confidence bounding box and calculated its IoU against the remaining candidates.
5. Suppressed redundant predictions whose IoU exceeded the configured threshold of 0.5.
6. Visualized the original detections and the retained bounding boxes before and after NMS.
7. Experimented with multiple IoU thresholds (0.3, 0.5, and 0.7) to understand their effect on duplicate suppression.

**Observation:** The NMS implementation successfully reduced six simulated bounding box predictions to three retained detections at an IoU threshold of 0.5. The retained predictions corresponded to the highest-confidence boxes with indices `[0, 3, 5]` and confidence scores `[0.95, 0.92, 0.88]`. This demonstrated how confidence-based filtering and IoU suppression remove redundant detections while preserving distinct objects.

**Google Colab notebook:**

[Open Day 14 -- One-Stage Object Detectors & NMS](https://colab.research.google.com/drive/15K7UGdqiP9SSDUa646OTbRU3MKcOHOEh?usp=sharing)

---

#### Day 15 -- The Ultralytics Framework on T4

**Task:** Explore the Ultralytics framework by loading pretrained YOLOv8n COCO weights and performing object detection on agricultural images and videos.

**Methodology and work completed:**
1. Installed the Ultralytics framework and imported the YOLO interface.
2. Loaded the pretrained `yolov8n.pt` model, containing 80 COCO object categories.
3. Uploaded an agricultural farm photograph containing a farmer, cattle, and farm machinery.
4. Executed YOLOv8 inference to generate bounding boxes, predicted class labels, and confidence scores.
5. Detected objects in the farm photograph, including cows, a person, and a truck.
6. Visualized the predicted bounding boxes and confidence scores using the Ultralytics result plotting interface.
7. Uploaded a farm video containing 319 frames and executed frame-by-frame object detection.
8. Generated annotated video output containing detected objects such as cows, sheep, trucks, and people.
9. Saved the processed video inference results to the Colab output directory.

**Observation:** The pretrained YOLOv8n model successfully performed object detection on both agricultural image and video inputs. Image inference identified two cows, one person, and one truck in the uploaded farm photograph. Video inference processed all 319 frames and generated annotated detection results, demonstrating the application of one-stage object detection to agricultural visual data.

**Execution note:** The recorded notebook used CPU inference (`CUDA available: False`) rather than the T4 GPU. The inference workflow completed successfully, but GPU acceleration was not active in that recorded run.

**Google Colab notebook:**

[Open Day 15 -- The Ultralytics Framework](https://colab.research.google.com/drive/1wl9db2YnbGVPix5bFjzpPYRLX79Mwcn4?usp=sharing)

## Day 16 -- Custom Ag Object Detection
**Task**: Fine-tune a pre-trained YOLOv8 model on a custom agricultural dataset and estimate crop yield by programmatically counting localized bounding boxes.
**Methodology and work completed**:
1. Programmatically constructed a localized YOLO-format directory structure (images/train and labels/train) and synthesized a mock image/annotation pair to validate the training pipeline without memory-heavy dataset downloads.
2. Engineered a data.yaml configuration file to map the local dataset paths and define the custom target classes (names: ['fruit']) for the Ultralytics engine.
3. Instantiated the pre-trained yolov8n.pt (Nano) architecture and initiated custom fine-tuning via m.train() over 20 epochs at a 640x640 resolution.
4. Executed model inference (m.predict()) on unseen test images and extracted the length of the resultant bounding box array (len(results[0].boxes)) to act as a programmatic yield proxy.

**Observation**: The Ultralytics YOLOv8 framework successfully utilized the data.yaml map to override its default COCO classes and learn the custom agricultural target. The programmatic extraction of the bounding box count provides a scalable, automated proxy for estimating physical crop yield. However, because computer vision models cannot detect heavily occluded targets, these proxy counts must be treated as baseline estimates requiring physical harvest calibration
**Google Colab notebook**:
[Open Day 16 -- Custom Ag Object Detection](https://colab.research.google.com/drive/1TY-qR5F00cMutFp9ocqm27it9PmSMor_?usp=sharing)




