import random as rnd
import copy
import numpy as np # numpy here just for offering tanh fn 
def MatrixAdd(a,b):
    if not a or not a[0]:
        raise ValueError("matrix a must exist")
    if not b or not b[0]:
        raise ValueError("matrix b must exist")
    
    rowsA = len(a)
    colsA = len(a[0])
    rowsB = len(b)
    colsB = len(b[0])

    if any(len(row) != colsA for row in a) or any(len(row) != colsB for row in b):
        raise ValueError("all rows must have equal lengths")

    if rowsA != rowsB:
        raise ValueError("MAtrix addition can't be done due to unequalness of numbers of rows")
    if colsA != colsB:
        raise ValueError("MAtrix addition can't be done due to unequalness of numbers of columns")
    c=[]
    for n,m in zip(a,b):
        d = []
        for x,y in zip(n,m):
            d.append(x+y)
        c.append(d)
    return c


def MatrixMult(a,b):
    if not a or not b or not a[0] or not b[0]:
        raise ValueError("Matricies must exist")

    rowsA = len(a)
    rowsB = len(b)
    colsA = len(a[0])
    colsB = len(b[0])

    if any(len(row) != colsA for row in a) or any(len(row) != colsB for row in b):
        raise ValueError("All rows of matricies must have the same size")

    if colsA != rowsB:
        raise ValueError("Matrix multiplication can't be done due to number of columns of a doesn't equal number of rows of b")


    c = []
    for i in range(rowsA):
        d = []
        for j in range(colsB):
            e = 0
            for k in range(colsA):
                e += a[i][k] * b[k][j]
            d.append(e)
        c.append(d)
    return c

def MatrixTrans(a):
    if not a or not a[0]:
        raise ValueError("matrix a must exist")

    rows = len(a)
    cols = len(a[0])
    if any(len(row) != cols for row in a):
        raise ValueError("all rows must have equal lengths")
    
    c = []
    for i in range(cols):
        d = []
        for j in range(rows):
            d.append(a[j][i])
        c.append(d)
    return c


def Matrixfn(a, fn):
    if not a or not a[0]:
            raise ValueError("matrix a must exist")
    
    rows = len(a)
    cols = len(a[0])
    if any(len(row) != cols for row in a):
        raise ValueError("all rows must have equal lengths")
        
    c = []
    for i in range(rows):
        d = []
        for j in range(cols):
            d.append(fn(a[i][j]))
        c.append(d)
    return c



def DeLU(x):
    z = 1.0
    z -= np.tanh(x) **2
    return z

class Activation:

  def __init__(self,in_features,out_features,act_fn,act_grad):
    self.act_grad = act_grad
    self.act_fn = act_fn
    self.b = [[0.0] for _ in range(out_features)]
    self.W = []
    for n in range(out_features):
        d = []
        for m in range(in_features):
          d.append(rnd.random())
        self.W.append(d)
    self.x = None
    self.z = None

  def forward(self, x):
    self.x = copy.deepcopy(x)
    self.z = MatrixAdd(self.b, MatrixMult(self.W, x))
    return Matrixfn(self.z, self.act_fn)

  def backward(self, gradient, lr=0.01):
    # Elementwise dZ = dA * f'(Z)
    # dz = [
    #     [
    #         gradient[r][c] * self.act_grad(self.z[r][c])
    #         for c in range(len(gradient[0]))
    #     ]
    #     for r in range(len(gradient))
    # ]
    dz = []
    for r in range(len(gradient)):
        d = []
        for c in range(len(gradient[0])):
            d.append(gradient[r][c] * self.act_grad(self.z[r][c]))
        dz.append(d)
    dW = MatrixMult((self.x) , MatrixTrans(dz))

    dx = MatrixMult(MatrixTrans(dz), (self.W))

    # Update weights in place using row and column indices
    for r, row in enumerate(self.W):
      for c in range(len(row)):
        row[c] -= lr * dW[c][r]

    # Update all entries of bias in place
    for r, row in enumerate(self.b):
      for c in range(len(row)):
        row[c] -= lr * dz[r][c]

    return dx

class Network:
    def __init__(self,layerlist,act_fn,act_grad):
        self.layers = []
        for i in range(len(layerlist)):
            self.layers.append(Activation(layerlist[i-1],layerlist[i],act_fn,act_grad))

    def forward(self, x):
        z = copy.deepcopy(x)
        for i in range(len(self.layers) -1):
            i += 1
            z = self.layers[i].forward(z)
        self.x = z

    def grad(self,x,target):
        return MatrixAdd(x,Matrixfn(target,lambda x: -1*x))
    
    def backward(self,trg, lr = 0.01):
        dZ = self.layers[len(self.layers)-1].backward(self.grad(self.x,trg),lr)
        dZ = MatrixTrans(dZ)
        for i in range(len(self.layers) -2):
            i = len(self.layers) - i -2
            dZ = self.layers[i].backward(dZ,lr)
            dZ = MatrixTrans(dZ)

    def loss(self,target):
        total = 0
        for i in range(len(self.x)):
            total += (self.x[i][0] - target[i][0]) **2
        print(total)

layer = Activation(2,4,np.tanh,DeLU)
ist  = [2,5,5,4]
net = Network(ist,np.tanh,DeLU)


a = [[0.0],[1.23]]


net.forward((a))
b = [[0.5],[1.],[-0.2],[-0.75]]
net.loss(b)
net.backward(b)

a = [[0.0],[1.23]]


net.forward((a))
b = [[0.5],[1.],[-0.2],[-0.75]]
net.loss(b)
net.backward(b,0.1)
