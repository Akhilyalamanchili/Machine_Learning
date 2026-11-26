import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
Y = np.array([[0],[1],[1],[0]])
def sigmoid(z):
    return 1/(1+np.exp(-z))

def backward_prop(a1,a2,X,Y,w2):
    m =X.shape[0]
    dz2=a2-Y
    dz1=(dz2@w2.T)*a1*(1-a1)
    dw2=a1.T@dz2/m
    db2=np.sum(dz2,axis=0,keepdims=True)/m
    print(db2)
    dw1=X.T@dz1/m
    db1=np.sum(dz1,axis=0,keepdims=True)/m 

    return dw1,db1,dw2,db2
def gradient_decent(w1,b1,w2,b2,X,Y):
    epoc=2000
    alpha=1
    while epoc>0:
        z1,a1,z2,a2=forward_prop(w1,b1,w2,b2,X)

        dw1,db1,dw2,db2 = backward_prop(a1,a2,X,Y,w2)

        w1-=alpha*dw1
        w2-=alpha*dw2
        b1-=alpha*db1
        b2-=alpha*db2
        epoc-=1
    return w2,b2
def forward_prop(w1,b1,w2,b2,X):
    z1=X@w1+b1
    a1=sigmoid(z1)
    z2=a1@w2+b2
    a2=sigmoid(z2)
    return z1,a1,z2,a2

def final(w1,b1,w2,b2,X):
    z1=X@w1+b1
    a1=sigmoid(z1)
    z2=a1@w2+b2
    a2=sigmoid(z2)
    return a2

rng =np.random.default_rng(42)
w1=rng.normal(size=(2,2))
b1=np.zeros((1,2))
w2=rng.normal(size=(2,1))
b2=np.zeros((1,1))

fw,fb=gradient_decent(w1,b1,w2,b2,X,Y)

fa=final(w1,b1,w2,b2,X)

print(fa)
