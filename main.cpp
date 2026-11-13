#include <iostream>
#include <algorithm>

#include "./include/math_functions.h"
#include "./include/helper_functions.h"
#include "./include/mnist.h"
#include "./tests/test_basic.h"
#include "./include/network.h"
#include "./include/read_text.h"

using namespace std;


void run_tests(){
    run_all_tests();
}

void test_matrix(){
    Matrix A(3, 1);
    // Matrix B(3, 2);

    // Fill A
    A(0, 0) = 1;
    A(1, 0) = 2;
    A(2, 0) = 3;

    Matrix At = A.transpose();

    Matrix AAT = At*A;

    AAT.print_matrix();
}

int main(){
    //train
    string trainImgFilename = "./archive/train-images-idx3-ubyte/train-images-idx3-ubyte";
    string trainLabelFilename = "./archive/train-labels-idx1-ubyte/train-labels-idx1-ubyte";

    //val
    string valImgFilename = "./archive/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte";
    string valLabelFilename = "./archive/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte";


    // auto train_data = get_data(trainImgFilename, trainLabelFilename);
    // auto val_data = get_data(valImgFilename, valLabelFilename);

    // NeuralNetwork nn;
    // nn.add_layer(784, 128);
    // // nn.add_layer(64);
    // // nn.add_layer(32);
    // nn.add_layer(10);

    // nn.gradient_descent(train_data, 0.01f, 100, val_data);

    // test_matrix();

    string filename = "./input.txt";
    string text = read_shi(filename,1000);
    

    auto [train_data, val_data] = get_data(text);
    print_vector(train_data);
    print_vector(val_data);

    return 0;
}


/*
accuracy achieved at last epoch:
1. with a single hidden [784->128->10] layer -> 98.23 (97.54 on latest)
2. [784->32->10] -> 96.59
3. [784->64->10] -> 97.37
4. [784->256->10] -> 97.81
5. [784->128->64->10] -> 97.79
6. with [784->64->32>10] layers -> 97.91
*/
