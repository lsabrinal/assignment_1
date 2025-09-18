#!/usr/bin/env python
# coding: utf-8

# In[113]:


#importing libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


# In[114]:


#number of rows, n, as 10,000 rows
n = 10000 

#4 random variables... 2 normally distributed
x1 = np.random.normal(0, 1, n)
x2 = np.random.normal(0, 1, n)

#... 2 uniformly distributed
x3 = np.random.uniform(0, 1, n)
x4 = np.random.uniform(0, 1, n)


# In[115]:


#my coefficients of choice
a1 = 1.5
a2 = -0.5
a3 = -1.5
a4 = 0.5
a5 = 1.0

#random noise
noise = np.random.normal(0, 0.2, n)

#y variable as a linear combination
y = ((a1 * x1) + (a2 * x2) + (a3 * x3) + (a4 * x4) + (a5 * x1**2) + noise)


# In[116]:


#creating dataframe
df = pd.DataFrame({
    'x1': x1,
    'x2': x2,
    'x3': x3,
    'x4': x4,
    'y': y
})

df['x1_squared'] = df['x1'] ** 2

df.head


# In[117]:


#split into feature and target variables
X = df[['x1', 'x2', 'x3', 'x4', 'x1_squared']]
y = df['y']

#training 70% of data set, testing 30%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3
)


# In[118]:


#fitting OLS model on training data
model = LinearRegression()
model.fit(X_train, y_train)

#predict with train and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

#computing Mean Standard Error on both data sets
mse_train = mean_squared_error(y_train, y_train_pred)
mse_test = mean_squared_error(y_test, y_test_pred)

print(mse_train)
print(mse_test)

print("Coefficients:", model.coef_)


# In[119]:


#variable for bootstrapping
boot = 10
bootstrap_samples = []

#sampling with replacement
for i in range(boot):
    sample_indices = np.random.choice(n, size=n, replace=True)
    bootstrap_sample = df.iloc[sample_indices]
    bootstrap_samples.append(bootstrap_sample)


# In[120]:


#list to store arrays
boot_list = []

#loop to fit OLS model on each bootstrap sample from above
for sample in bootstrap_samples:
    X_boot = sample[['x1', 'x2', 'x3', 'x4', 'x1_squared']]
    y_boot = sample['y']

    model = LinearRegression()
    model.fit(X_boot, y_boot)

    coef = np.concatenate([[model.intercept_], model.coef_])
    boot_list.append(coef)


# In[121]:


#converting above results to dataframe
coef_names = ['intercept', 'x1', 'x2', 'x3', 'x4','x1_squared']
bootstrap_df = pd.DataFrame(boot_list, columns=coef_names)

bootstrap_df


# In[122]:


#calcing mean and standard deviation of parameters with dataframe from above
means = bootstrap_df.mean()
std_dev = bootstrap_df.std()

print(means)
print(std_dev)


# In[135]:


#Looking at the results above and in Step 4 when I generated the training and test models, I believe my 
# coefficients from my training data were fairly accurate given the low MSE. This is supported by the results
# from above (Step 7) as the small std. deviation gives me confidence in my estimate. The bootstrapped samples
# also gives me the expected value of the coefficient, and they seem to line up very closely.


# In[ ]:




