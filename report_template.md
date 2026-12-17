# Lab 3 – Part A: Regression Report

## 1. Objective

The objective of this part is to develop and evaluate regression models to predict the median house value of districts in California using housing-related features.

The task is formulated as a supervised machine learning regression problem, where the model learns the relationship between the input features and the target variable (Median House Value).

Four different regression models are implemented and compared using two optimization algorithms, Batch Gradient Descent and Stochastic Gradient Descent, with and without L1 regularization.

## 2. Dataset and Preprocessing

The dataset contains information about California housing districts.

- **Dataset source:** Google Drive link provided in the lab handout.
- **Target column:** `Median_House_Value`.
- **Number of numeric input features:** 13.
- **Total number of records:** 20,640.

The 13 input features are:

1. Median_Income
2. Median_Age
3. Tot_Rooms
4. Tot_Bedrooms
5. Population
6. Households
7. Latitude
8. Longitude
9. Distance_to_coast
10. Distance_to_LA
11. Distance_to_SanDiego
12. Distance_to_SanJose
13. Distance_to_SanFrancisco

The following preprocessing operations were performed:

- **Missing Value Handling:** Missing numeric feature values were replaced using the median of the corresponding feature, calculated from the training data.
- **Feature Scaling:** StandardScaler was applied to standardize the input features. The scaler was fitted using only the training data and then applied to the validation and testing data.
- **Target Scaling:** The target variable was standardized using the training-set mean and standard deviation to improve gradient descent stability. Predictions were converted back to the original target units before calculating the evaluation metrics.

These operations help improve numerical stability and prevent data leakage from the validation and testing sets.

## 3. Data Splitting

The dataset was randomly divided into three subsets using `random_state = 42` to ensure reproducibility.

| Dataset | Percentage | Number of Samples |
|---|---:|---:|
| Training | 70% | 14,448 |
| Validation | 15% | 3,096 |
| Testing | 15% | 3,096 |
| **Total** | **100%** | **20,640** |

The training set was used to learn the model parameters.

The validation set was used to compare models and select suitable hyperparameters, including the learning rate and regularization strength.

The testing set was reserved for the final evaluation of the trained models on unseen data.

## 4. Models and Algorithms

Four regression models were implemented to compare the effects of different optimization algorithms and regularization techniques.

### 4.1 Ordinary Linear Regression Using Batch Gradient Descent

Batch Gradient Descent updates the model parameters using the gradient calculated from the entire training dataset.

The linear regression prediction function is:

\[
\hat{y}=w_0+\sum_{j=1}^{n}w_jx_j
\]

The objective is to minimize the Mean Squared Error:

\[
J(w)=\frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)^2
\]

At each iteration, the algorithm calculates the gradient using all training samples and updates the weights in the direction that reduces the error.

### 4.2 Ordinary Linear Regression Using Stochastic Gradient Descent

Stochastic Gradient Descent (SGD) uses one training sample at a time to update the model parameters.

Instead of calculating the gradient using the entire dataset, it calculates the prediction error for an individual sample and immediately updates the weights.

The training samples are shuffled during each epoch to improve the optimization process.

SGD generally performs smaller and more frequent updates than Batch Gradient Descent.

### 4.3 L1-Regularized Linear Regression Using Batch Proximal Gradient Descent

L1 regularization adds a penalty based on the absolute values of the feature coefficients to the original Mean Squared Error objective.

The objective function is:

\[
J(w)=\frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)^2
+\alpha\sum_{j=1}^{n}|w_j|
\]

The regularization parameter \(\alpha\) controls the strength of the penalty.

Batch Proximal Gradient Descent first performs a gradient update and then applies soft thresholding to the feature coefficients.

This encourages smaller coefficients and can make some coefficients exactly zero, potentially reducing the influence of unnecessary features.

The intercept is not penalized.

### 4.4 L1-Regularized Linear Regression Using Stochastic Gradient Descent

This model combines stochastic optimization with L1 regularization.

The weights are updated using individual training samples, while an additional L1 subgradient term penalizes the absolute values of the feature coefficients.

This approach combines the frequent updates of SGD with the coefficient-shrinking effect of L1 regularization.

The intercept is not penalized.

### 4.5 Hyperparameter Selection

Hyperparameters were selected using the validation dataset.

The tested learning rates were:

- 0.001
- 0.01
- 0.05

The tested L1 regularization strengths were:

- 0.001
- 0.01
- 0.1
- 1.0

The selected parameters were:

| Hyperparameter | Selected Value |
|---|---:|
| SGD learning rate (Linear) | 0.001 |
| Batch L1 regularization strength | 0.001 |
| SGD L1 regularization strength | 0.001 |
| SGD learning rate (L1) | 0.001 |
| Maximum epochs | 1,000 |
| Random state | 42 |

The configuration producing the lowest validation MSE was selected for each corresponding model.

## 5. Evaluation and Results

The four models were evaluated using Mean Squared Error (MSE) and R-squared (R²).

### 5.1 Evaluation Metrics

**Mean Squared Error (MSE)**

\[
MSE=\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2
\]

MSE measures the average squared difference between actual and predicted values. Lower values indicate better predictive performance.

**R-squared (R²)**

\[
R^2=1-\frac{\sum_{i=1}^{m}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{m}(y_i-\bar{y})^2}
\]

R² measures the proportion of variation in the target variable explained by the model. Values closer to 1 indicate better predictive performance.

### 5.2 Experimental Results

The following table presents the actual results obtained from the experiment.

| Model | Validation MSE | Validation R² | Test MSE | Test R² |
|---|---:|---:|---:|---:|
| Batch GD - Linear | 4,923,763,265.86 | 0.6221 | 4,400,198,810.41 | 0.6672 |
| SGD - Linear | 5,015,108,210.34 | 0.6150 | 4,455,595,410.67 | 0.6630 |
| Batch GD - L1 | 4,930,730,855.41 | 0.6215 | 4,405,497,372.07 | 0.6668 |
| SGD - L1 | 5,023,309,616.61 | 0.6144 | 4,459,473,026.27 | 0.6628 |

### 5.3 Results Comparison

The experimental results show that **Batch Gradient Descent without regularization achieved the best overall performance**.

It obtained the lowest test MSE of 4,400,198,810.41 and the highest test R² of 0.6672.

The four models achieved relatively similar results, indicating that the choice of optimization algorithm and the addition of L1 regularization did not produce a substantial difference in predictive performance.

## 6. Sample Inference

To demonstrate the prediction process, one sample was selected from the testing dataset.

The actual median house value of this sample was:

\[
y=100,000
\]

The four models generated the following predictions:

| Model | Actual Value | Predicted Value | Absolute Error |
|---|---:|---:|---:|
| Batch GD - Linear | 100,000 | 111,154.40 | 11,154.40 |
| SGD - Linear | 100,000 | 107,337.56 | 7,337.56 |
| Batch GD - L1 | 100,000 | 111,102.55 | 11,102.55 |
| SGD - L1 | 100,000 | 107,345.58 | 7,345.58 |

For this particular sample, SGD without regularization produced the closest prediction, with an absolute error of approximately $7,337.56.

However, this individual prediction does not determine the overall best model. When evaluating the complete testing dataset, Batch Gradient Descent without regularization achieved the best performance.

## 7. Actual vs. Predicted Visualization

An Actual vs. Predicted scatter plot was generated for the best-performing model, Batch Gradient Descent without regularization.

The horizontal axis represents the actual median house values, while the vertical axis represents the predicted values.

Each point represents one testing sample. The dashed diagonal line represents perfect predictions, where the predicted value equals the actual value.

The visualization demonstrates the following observations:

1. **Positive Relationship:** The predicted values generally increase as the actual house values increase, indicating that the model successfully learned a relationship between the input features and the target variable.

2. **Prediction Errors:** Some points are considerably distant from the diagonal line, indicating differences between actual and predicted values.

3. **Underestimation of Expensive Houses:** The model tends to underestimate some expensive houses, particularly those with actual values near the upper limit of the dataset.

4. **Negative Predictions:** A few predictions are negative. This is a limitation of ordinary linear regression because it does not impose a constraint requiring predicted house values to be nonnegative.

Overall, the graph is consistent with the model's test R² of 0.6672 and demonstrates that the model captures the general trend but does not produce perfect predictions.

## 8. Discussion

The experimental results allow us to answer the following questions:

### Which model achieved the best performance?

Batch Gradient Descent without regularization achieved the best performance, obtaining the lowest test MSE (4,400,198,810.41) and the highest test R² (0.6672).

### Did Batch Gradient Descent or SGD perform better?

Batch Gradient Descent performed slightly better than SGD for both ordinary linear regression and L1-regularized regression.

This may be explained by its more stable parameter updates, since it calculates each gradient using the entire training dataset.

However, the performance differences between the two optimization algorithms were relatively small.

### Did L1 regularization improve the results?

L1 regularization slightly worsened the test performance in this experiment.

For Batch Gradient Descent, the test MSE increased from 4,400,198,810.41 to 4,405,497,372.07.

For SGD, it increased from 4,455,595,410.67 to 4,459,473,026.27.

This indicates that L1 regularization did not provide a noticeable improvement with the selected regularization strength.

Regularization is not guaranteed to improve every model or dataset.

### Was there a noticeable difference between validation and testing performance?

All four models achieved slightly better results on the testing dataset than on the validation dataset.

Their test MSE values were lower, while their test R² values were higher.

This does not indicate a problem. It can happen because the validation and testing subsets contain different samples and may have slightly different distributions or difficulty levels.

The results do not show evidence of a substantial deterioration in generalization performance on the testing set.

### What explains the differences between the models?

The differences can be attributed to the optimization methods and regularization techniques.

Batch Gradient Descent uses all training samples for each update, producing more stable gradient estimates. SGD updates the parameters using individual samples, which can introduce more variation during optimization.

L1 regularization adds a penalty to the objective function. Although this can reduce overfitting in some cases, the selected regularization strength did not improve predictive performance in this experiment.

## 9. Conclusion

In this experiment, four regression models were implemented and evaluated using the California housing dataset.

The models compared ordinary linear regression and L1-regularized linear regression using Batch Gradient Descent and Stochastic Gradient Descent.

The results showed that Batch Gradient Descent without regularization achieved the best overall performance, with a test MSE of 4,400,198,810.41 and an R² of 0.6672.

Batch Gradient Descent performed slightly better than SGD, while L1 regularization did not improve the predictive performance for the selected hyperparameters.

The Actual vs. Predicted visualization confirmed that the model learned a positive relationship between housing features and median house values, although some prediction errors and limitations remained.

In conclusion, ordinary linear regression using Batch Gradient Descent was the most effective of the four approaches for this dataset and experimental configuration.