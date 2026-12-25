#Importing da lib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression

#setting random seed
np.random.seed(2007)

#taking the dataset as an array
dataset = np.genfromtxt(Path(__file__).with_name('Salary_Data.csv'), delimiter=',', dtype=float, autostrip=True, skip_header=1, usecols=(0,1))
# columns (0 is YearsExperience), (1 is Salary)
# 30 rows of data and one heading row

#compute regression w/ one feature (years of experience) to predict salary

#taking the feature and target into different arrays
years_experience = dataset[:,0]
salary = dataset[:,1]

#suffle
n = len(dataset)
shuffled_idx = np.random.permutation(n)

#apply shuffle to both arrays
salary_shuffled = salary[shuffled_idx]
years_experience_shuffled = years_experience[shuffled_idx]

#setting splitpoint
splitpoint = 24

#take 24 rows for training and the remaining 6 for testing
x_train = years_experience_shuffled[:splitpoint]
x_test = years_experience_shuffled[splitpoint:]
y_train = salary_shuffled[:splitpoint]
y_test = salary_shuffled[splitpoint:]

#standardising
x_train_mean = x_train.mean()
x_train_std = x_train.std() 

#scaling
x_train_scaled = (x_train - x_train_mean) / x_train_std
x_test_scaled = (x_test - x_train_mean) / x_train_std


# TO SOLVE: Y (SALARY) = B + W*X(years of experience scaled)

#makeing the matrices to solve - 
#first make a 1D array full of ones to make the second collumn
ones_collumn = np.ones((len(x_train_scaled),1))
#gotta reshape x array so we can give it 2D and then stack it
x_train_collumn = x_train_scaled.reshape(-1,1)
#final matrices filled with feature train values
X_train = np.hstack([x_train_collumn,ones_collumn])
#initialising weights as zeroes
weights_MSE = np.zeros(2)

#making test matrices
ones_collumn_2 = np.ones((len(x_test_scaled),1))
x_test_collumn = x_test_scaled.reshape(-1,1)
X_test = np.hstack([x_test_collumn,ones_collumn_2])


#making the predictions now - 
#standalone predict
def prediction_elementwise(x,w,b):
    return x*w + b


#matrix prediction
def predict(X,weights):
    #multiplying the matrices to get prediction
    return X @ weights


#Mean Square Error (MSE) Function
def mean_square_error(y_actual, y_predicted):
    #subtract
    errors = y_actual - y_predicted
    #square
    squared_errors = errors ** 2
    #mean
    MSE = np.mean(squared_errors)
    return MSE


#r squared
def r_squared(y_actual, y_predicted):
    #ss = sum of squares
    ss_residual = np.sum((y_actual - y_predicted) ** 2)
    ss_total = np.sum((y_actual - y_actual.mean()) ** 2)
    return 1 - (ss_residual / ss_total)




##gradient descent - converging on weights

#learning rate and iteration
#try lr = 0.5 and n  = 1
learning_rate_MSE = 0.01
n_iterations_MSE = 2**9


#tracking progreesss
loss_history_MSE = []

#trainging loop MSE
for i in range(n_iterations_MSE):

    #predict the y values ising current weights
    Y_predicted = predict(X_train,weights_MSE)
    #record the loss
    loss = mean_square_error(y_train, Y_predicted)
    #add loss to list
    loss_history_MSE.append(loss)

    #taking gradient(derivative) 
    gradient = (-2/len(X_train)) * X_train.T @ (y_train - Y_predicted)
    #updating weight to converge on the perfect weights
    weights_MSE = weights_MSE - (learning_rate_MSE * gradient)


#plot iteration vs error MSE
plt.plot(loss_history_MSE)
plt.yscale("log")
plt.xlabel("iteration")
plt.ylabel("MSE")
plt.title("Training loss over time")
plt.show()


#plot salary vs years of experience with the MSE fitted line
plt.scatter(x_train, y_train, alpha=0.3, label="train data")
x_range = np.linspace(x_train.min(), x_train.max(), 100)      # raw, for the axis
x_range_scaled = (x_range - x_train_mean) / x_train_std       # scaled, for prediction
y_line = weights_MSE[0] * x_range_scaled + weights_MSE[1]
plt.plot(x_range, y_line, color="red", label="fitted line")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.show()


#compare test data with the new line MSE
plt.scatter(x_test, y_test, alpha=0.3, label="test data")
x_range = np.linspace(x_test.min(), x_test.max(), 100)
x_range_scaled = (x_range - x_train_mean) / x_train_std       # note: still x_train's mean/std
y_line = weights_MSE[0] * x_range_scaled + weights_MSE[1]
plt.plot(x_range, y_line, color="red", label="fitted line")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.show()


#final compare

#final weights after converging MSE
print()
print("final weights from MSE [w, b]:", weights_MSE)
print(f"Final Equation (MSE) is: Salary(y) = {weights_MSE[1]} + {weights_MSE[0]}*scaled_years_experience(x)")
print()
print("final training loss MSE:", loss_history_MSE[-1])


#compare with test data - MSE model
print()
Y_test_predicted = predict(X_test, weights_MSE)
test_mse = mean_square_error(y_test, Y_test_predicted)
print("test MSE (NumPy model):", test_mse)
print(f"differnce in errors(from MSE) is {abs(test_mse-loss_history_MSE[-1])}")


#r squared value - MSE model
print()
test_r2 = r_squared(y_test, Y_test_predicted)
print("test R² (NumPy model):", test_r2)

#training using scikit-learn on the same training data
model = LinearRegression()
model.fit(x_train.reshape(-1,1), y_train)

#making predictions on the same test data
pred = model.predict(x_test.reshape(-1,1))

#evaluating using my own functions
print()
print("test MSE (scikit-learn model):", mean_square_error(y_test, pred))
print("test R² (scikit-learn model):", r_squared(y_test, pred))
