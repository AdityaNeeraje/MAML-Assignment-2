import numpy as np
import matplotlib.pyplot as plt

A=np.array([[4,1],[1,3]])
b=np.array([1,2])

m=np.linalg.eigvals(A)
true_optima=np.linalg.solve(A,b)
optimal_value=0.5*true_optima.dot(A).dot(true_optima)-b.dot(true_optima)
sv_decomposition = np.linalg.svd(A)
eigenvalues, eigenvectors = np.linalg.eig(A)
print("Eigenvalues of A:", m)
print("Eigenvectors of A:", eigenvectors)
# print(eigenvectors.dot(np.diag(m)).dot(eigenvectors.T))
# exit()
def gradient_descent(A, b, lr=1e-3, iters=100):
    x=np.zeros(b.shape)
    errors=[]
    for i in range(iters):
        x=x-lr*(A.dot(x)-b)
        errors.append(0.5*x.dot(A).dot(x)-b.dot(x)-optimal_value)
    return (x, errors)

def nesterov_manual(Q, Diag, lr=1e-3, beta=0, iters=100):
    z=-Q.T.dot(true_optima)
    zs=[z[1], z[1]]
    a=2*(1-np.sqrt(m[1]/m[0]))
    b=(1-np.sqrt(m[1]/m[0]))**2
    errors=[]
    for i in range(iters):
        zs.append(a*zs[-1]-b*zs[-2])
        # y_k=x+beta*v
        # v=beta*v - lr*(Q.dot(Diag).dot(Q.T).dot(y_k)-b)
        # x=x+v
        # print(zs[-1])
        errors.append(0.5*m[1]*(zs[-1]**2))
        # errors.append(0.5*x.dot(A).dot(x)-b.dot(x)-optimal_value)
    return (z, errors)

def nesterov_accelerated_gradient(A, b, lr=1e-3, beta=0, iters=100):
    x=np.zeros(b.shape)
    # print(eigenvectors.T.dot(x-true_optima))
    v=np.zeros(b.shape)
    errors=[]
    for i in range(iters):
        # y_k=x+beta*v
        # v=beta*v - lr*(A.dot(y_k)-b)
        # x=x+v
        y_k=x+v
        x_new=y_k - lr*(A.dot(y_k)-b)
        v=beta*(x_new - x)
        # errors.append(np.linalg.norm(x_new-true_optima)**2+np.linalg.norm(x-true_optima)**2)
        x=x_new
        # errors.append((eigenvectors.T).dot(x-true_optima)[1])
        # Eigenvalues transpose . (x-true_optima)
        # print(0.5*x.dot(A).dot(x)-b.dot(x)-optimal_value, 0.5*m[1]*(eigenvectors.T).dot(x-true_optima)[1]**2)
        errors.append(0.5*x.dot(A).dot(x)-b.dot(x)-optimal_value)
    return (x, errors)

def safe_log(errors):
    return np.log(np.maximum(np.array(errors), 1e-15))

def print_slope(algo_name, errors):
    errors=np.array(errors)
    errors=errors[errors>1e-15]
    x=np.arange(len(errors))
    A=np.vstack([x,np.ones(len(x))]).T
    m,c=np.linalg.lstsq(A, safe_log(errors), rcond=None)[0]
    print(f"Slope of {algo_name}:", m)

max_iters=50
x, errors=gradient_descent(A,b,lr=1/max(m),iters=max_iters)
# (np.sqrt(max(m))-np.sqrt(min(m)))/(np.sqrt(max(m))+np.sqrt(min(m))) is taken from https://pages.cs.wisc.edu/~yudongchen/cs726_sp23/Lecture_9_10_accelerated_GD.pdf
x2, errors2=nesterov_accelerated_gradient(A,b,lr=1/max(m),beta=(np.sqrt(max(m))-np.sqrt(min(m)))/(np.sqrt(max(m))+np.sqrt(min(m))),iters=max_iters)
x3, errors3=gradient_descent(A,b,lr=2/(m[0]+m[1]),iters=max_iters)
x4, errors4=nesterov_manual(eigenvectors, np.diag(m), lr=1/max(m), beta=(np.sqrt(max(m))-np.sqrt(min(m)))/(np.sqrt(max(m))+np.sqrt(min(m))), iters=max_iters)
# print(safe_log(errors2))
# errors2=0.5*m[1]*np.array(errors2)**2
# print(errors4)
# print(errors2)
# errors2[:-1]+=errors2[1:]
# errors4[:-1]+=errors4[1:]
# print((errors2[2:]+errors2[1:-1])/(errors2[1:-1]+errors2[:-2]))
# print(np.sqrt(np.abs(errors2[1:])/np.abs(errors2[:-1])))
# print(np.sqrt(np.abs(errors4[1:])/np.abs(errors4[:-1])))
# print((np.abs(errors2[2:])**2+np.abs(errors2[1:-1])**2)/np.abs(errors2[:-2])**2+np.abs(errors2[1:-1])**2)
# print(np.abs(errors2))
# exit()
print_slope("Gradient Descent", errors)
print_slope("Nesterov Accelerated Gradient", errors2)
print_slope("Gradient Descent with lr=2/(m+M)", errors3)
plt.plot(safe_log(errors))
plt.plot(safe_log(errors2))
plt.plot(safe_log(errors3))
# plt.plot(safe_log(errors4))
plt.ylim(np.log(1e-15))
plt.legend(["Gradient Descent","Nesterov Accelerated Gradient", "Gradient Descent with lr=2/(m+M)"])
# plt.yscale('log')
plt.xlabel("Iterations")
plt.ylabel("Log Error")
plt.title("Gradient Descent Convergence")
plt.savefig("gradient_descent.png")

