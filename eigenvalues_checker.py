import numpy as np

A = np.array([[4, 1], [1, 3]])
m = np.linalg.eigvals(A)
m = np.sort(m)
alpha=1/m[1]
beta=(np.sqrt(m[1])-np.sqrt(m[0]))/(np.sqrt(m[1])+np.sqrt(m[0]))
T = np.hstack([np.vstack([(1+beta)*(np.eye(A.shape[0])-alpha*A), np.eye(A.shape[0])]), np.vstack([-beta*(np.eye(A.shape[0])-alpha*A), np.zeros_like(A)])])
print(T)
print("Eigenvalues of A:", m)
print("Eigenvalues of the iteration matrix T:", np.abs(np.linalg.eigvals(T)))