def matmul(A, B):
    len_Ar = len(A)
    len_Bc = len(B[0])
    result = []

    for i in range(len_Ar):
        row = []
        for j in range(len_Bc):
            total = 0
            for k in range(len(A[i])):
                total += A[i][k] * B[k][j]
            row.append(total)
        result.append(row)
    return result

def matvec(A,x) :
    len_Ar = len(A)
    result = []
    for i in range(len_Ar) :
        len_Ac = len(A[i])
        sum = 0
        for j in range(len_Ac) :
            sum += A[i][j] * x[j]
        result.append(sum)
    return result

def transpose(A) :
    result = []
    for i in range(len(A[0])):
        row = []
        for j in range(len(A)):
            row.append(A[j][i])
        result.append(row)
    return result

def outer(a, b) :
    #implement a b transpose 
    result = []
    for i in range(len(a)) :
        row = []
        for j in range(len(b)):
            row.append(a[i] * b[j])
        result.append(row)
    return result

def matrix_add(A, B) :
    return [vector_add(A[i], B[i]) for i in range(len(A))]

def matrix_sub(A, B):
    pass

def vector_add(a, b):
    result = []
    for i in range(len(a)) :
        result.append(a[i] + b[i])
    return result

def vector_sub(a, b):
    result = []
    for i in range(len(a)) :
        result.append(a[i] - b[i])
    return result

def matrix_scale(A, k):
    return [vector_scale(row, k) for row in A]

def vector_scale(a, k):
    return [value *k for value in a]

def hadamard(a, b):
    # implement elementwise product 
    result = []
    for i in range(len(a)):
        result.append(a[i] * b[i])
    return result

