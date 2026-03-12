import numpy as np
from queue import Queue
from matplotlib import pyplot as plt
from time import time
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
parser.add_argument('--scale', type=str, default="True", help='Whether to scale rows or not')
args = parser.parse_args()

m=30
n=20

# seed=int(time())%1000
# seed=279
seed=args.seed
scale=args.scale
np.random.seed(seed)
print(seed)
A = np.random.randn(m, n)   
if scale == "True":
    A/=np.linalg.norm(A, axis=1, keepdims=True)
    scaling_factors=np.random.uniform(0, 1, (m, 1))
    A*=scaling_factors
### NOTE: Check if this is what is the intended rescaling
else:
    A/=np.linalg.norm(A, axis=1, keepdims=True)
    scaling_factors=np.random.uniform(0, 1, (m, 1))
    A*=scaling_factors
# print(np.sum(A, axis=1))
# exit()
row_norms=np.sum(A**2, axis=1)
row_norms_norm=row_norms/np.sum(row_norms)
# print(row_norms)
x_opt = np.random.randn(n)

b=A.dot(x_opt)

queue=Queue()
x=np.zeros(n)
eigs=np.linalg.eigvals(A.T.dot(A))
max_eigenvalue_squared=np.max(eigs)/m
min_eigenvalue_squared=np.min(eigs)/m   
condition_number_squared=np.linalg.norm(A)**2/(m*min_eigenvalue_squared)
# condition_number_squared=(m*max_eigenvalue_squared)/(m*min_eigenvalue_squared)
# print(condition_number_squared)
product_term=np.linalg.norm(x_opt)**2
count=1
errors=[]
normalized=True
while True:
    count+=1
    # print(np.linalg.norm((x-x_opt))**2, product_term)
    if normalized:
        if queue.qsize()==0:
            residuals=A.dot(x)-b
            residuals_row_norms = row_norms*row_norms
            residuals_row_norms_norm = residuals_row_norms/np.sum(residuals_row_norms)
            for i in np.random.choice(m, size=1, p=row_norms_norm):
                queue.put(i)
    i=queue.get()
    term = (A[i].dot(x)-b[i])
    # print(term, max_eigenvalue, min_eigenvalue)
    if normalized:
        x-=term*A[i]/row_norms[i]
    product_term*=1-(1/condition_number_squared)
    errors.append((np.linalg.norm(((x-x_opt)))**2, product_term))
    if errors[-1][0]<1e-5 or count == 100000:
        break

# print()
# print(errors[:10])

# print([err for err in errors if err[0]>err[1]])
# print(len([err for err in errors if err[0]>err[1]]))
print(len(errors))

# plt.plot([np.log(err[0]) for err in errors])
# plt.plot([np.log(err[1]) for err in errors])
# plt.legend(['Actual Error Norm Squared', 'Predicted Error Norm Squared'])
# plt.xlabel('Iterations')
# plt.ylabel('Log Error Norm Squared')
# plt.savefig(f'./new_tests/randomized_kaczmarcz_{seed}.png')