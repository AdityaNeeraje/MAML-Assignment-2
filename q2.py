import numpy as np
from queue import Queue
m=30
n=20

np.random.seed(42)

A = np.random.randn(m, n)   
# A/=np.sum(A, axis=1, keepdims=True)
### NOTE: Check if this is what is the intended rescaling
scaling_factors=np.random.uniform(0, 1, (m, 1))
A*=scaling_factors
row_norms=np.sum(A**2, axis=1)
row_norms_norm=row_norms/np.sum(row_norms)
x_opt = np.random.randn(n)

b=A.dot(x_opt)

queue=Queue()
x=np.zeros(n)
eigs=np.linalg.eigvals(A.T.dot(A))
max_eigenvalue_squared=np.max(eigs)/m
min_eigenvalue_squared=np.min(eigs)/m   
condition_number_squared=np.linalg.norm(A)**2/(m*min_eigenvalue_squared)
condition_number_squared=(m*max_eigenvalue_squared)/(m*min_eigenvalue_squared)
# print(condition_number_squared)
product_term=np.linalg.norm(x_opt)**2
count=1
errors=[]
normalized=False
while True:
    count+=1
    print(np.linalg.norm(x-x_opt)**2, product_term)
    if normalized:
        if queue.qsize()==0:
            for i in np.random.choice(m, size=100, p=row_norms_norm):
                queue.put(i)
    else:
        if queue.qsize()==0:
            for i in np.random.choice(m, size=100):
                queue.put(i)
    i=queue.get()
    term = (A[i].dot(x)-b[i])/m
    # print(term, max_eigenvalue, min_eigenvalue)
    if normalized:
        x-=term*A[i]*(2*m/(min_eigenvalue_squared+max_eigenvalue_squared))/row_norms[i]
    else:
        x-=term*A[i]*(2/(min_eigenvalue_squared+max_eigenvalue_squared))
    product_term*=1-1/condition_number_squared
    errors.append((np.linalg.norm(x-x_opt)**2, product_term))
    if np.linalg.norm(x-x_opt)<1e-5 or count == 10000:
        break

print(len([err for err in errors if err[0]>err[1]]))
print(len(errors))