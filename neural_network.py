#!/usr/bin/env python3
"""
从零实现神经网络（纯 Python，无任何第三方库）
包含：矩阵运算、ReLU/Sigmoid 激活、反向传播、梯度下降
任务：学习 XOR 问题（单层感知机无法解决的经典非线性问题）
这就是深度学习的核心原理，GPT 的每一层都在做同样的事，只是规模大亿万倍。
"""
import random, math

random.seed(42)

def sigmoid(x): return 1 / (1 + math.exp(-x))
def sigmoid_deriv(y): return y * (1 - y)
def relu(x): return max(0.0, x)

class NeuralNetwork:
    def __init__(self, layers):
        """layers: [输入维度, 隐藏层..., 输出维度]"""
        self.weights, self.biases = [], []
        for i in range(len(layers) - 1):
            # Xavier 初始化
            scale = math.sqrt(2.0 / (layers[i] + layers[i+1]))
            self.weights.append([[random.gauss(0, scale) for _ in range(layers[i])]
                                 for _ in range(layers[i+1])])
            self.biases.append([0.0] * layers[i+1])

    def forward(self, x):
        activations = [x]
        for W, b in zip(self.weights, self.biases):
            z = [sum(w * a for w, a in zip(row, activations[-1])) + bias
                 for row, bias in zip(W, b)]
            activations.append([sigmoid(v) for v in z])
        return activations

    def train(self, X, Y, epochs=3000, lr=0.5):
        for epoch in range(epochs):
            total_loss = 0
            for x, y in zip(X, Y):
                acts = self.forward(x)
                # 输出层误差
                delta = [(a - t) * sigmoid_deriv(a) for a, t in zip(acts[-1], y)]
                total_loss += sum((a - t) ** 2 for a, t in zip(acts[-1], y))
                deltas = [delta]
                # 反向传播
                for l in range(len(self.weights) - 1, 0, -1):
                    d = [sum(self.weights[l][k][j] * deltas[0][k]
                             for k in range(len(deltas[0]))) * sigmoid_deriv(acts[l][j])
                         for j in range(len(acts[l]))]
                    deltas.insert(0, d)
                # 梯度下降更新
                for l in range(len(self.weights)):
                    for i in range(len(self.weights[l])):
                        for j in range(len(self.weights[l][i])):
                            self.weights[l][i][j] -= lr * deltas[l][i] * acts[l][j]
                        self.biases[l][i] -= lr * deltas[l][i]
            if epoch % 500 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch:4d}  Loss {total_loss/len(X):.6f}")

    def predict(self, x):
        return self.forward(x)[-1]

if __name__ == "__main__":
    # XOR 数据集：相同为0，不同为1
    X = [[0,0],[0,1],[1,0],[1,1]]
    Y = [[0],[1],[1],[0]]
    net = NeuralNetwork([2, 8, 1])   # 2输入 -> 8隐藏神经元 -> 1输出
    print("训练神经网络学习 XOR...")
    net.train(X, Y)
    print("\n预测结果：")
    for x, y in zip(X, Y):
        p = net.predict(x)[0]
        print(f"  {x} -> {p:.4f}  (期望 {y[0]}, {'✓' if round(p)==y[0] else '✗'})")
