# pragma once
#include <vector>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <utility>

using std::vector;
using std::pair;


class Matrix{
private:
    vector<float> data;
    size_t rows;
    size_t cols;
public:
    Matrix(size_t rows, size_t cols) : rows(rows), cols(cols) {
        data.resize(rows*cols, 0.0f);
    }

    float& operator()(size_t row, size_t col){
        if (row >= rows || col >= cols)
            throw std::out_of_range("Matrix index out of range");
        return data[row*cols + col];
    }

    float operator()(size_t row, size_t col) const{
        if (row >= rows || col >= cols)
            throw std::out_of_range("Matrix index out of range");
        return data[row * cols + col];
    }

    Matrix transpose() const{
        Matrix res(cols, rows);

        for(size_t i=0;i<rows;i++){
            for(size_t j=0;j<cols;j++){
                res(j,i) = (*this)(i,j);
            }
        }
        return res;
    }

    Matrix operator+(const Matrix& other) const{
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("Matrix dimensions must match");

        Matrix result(rows, cols);

        for (size_t i = 0; i < data.size(); i++) {
            result.data[i] = data[i] + other.data[i];
        }

        return result;
    }

    Matrix operator-(const Matrix& other) const{
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("Matrix dimensions must match");

        Matrix result(rows, cols);

        for (size_t i = 0; i < data.size(); i++) {
            result.data[i] = data[i] - other.data[i];
        }

        return result;
    }

    Matrix operator*(const Matrix& other) const{
        if (cols != other.rows)
            throw std::invalid_argument("Incompatible matrix dimensions");

        Matrix result(rows, other.cols);

        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < other.cols; j++) {
                for (size_t k = 0; k < cols; k++) {
                    result(i, j) += (*this)(i, k) * other(k, j);
                }
            }
        }

        return result;
    }

    Matrix operator*(double scalar) const{
        Matrix result(rows, cols);

        for (size_t i = 0; i < data.size(); i++) {
            result.data[i] = data[i] * scalar;
        }

        return result;
    }

    Matrix hadamard(const Matrix& other) const{
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("Matrix dimensions must match");

        Matrix result(rows, cols);

        for (size_t i = 0; i < data.size(); i++) {
            result.data[i] = data[i] * other.data[i];
        }

        return result;
    }

    void print_matrix(){
        for(size_t i=0;i<rows;i++){
            for(size_t j=0;j<cols;j++){
                std::cout<<data[i*cols + j]<<" ";
            }
            std::cout<<std::endl;
        }
    }

    pair<size_t, size_t> get_size() const {
        return {rows, cols};
    }

    bool is_empty() const{
        return data.empty();
    }
};


float vector_dot_product(const vector<float>& a, const vector<float>& b);
vector<float> vector_add(const vector<float>& a, const vector<float>& b);
vector<float> vector_subtract(const vector<float>& a, const vector<float>& b);
vector<float> vector_scale(const vector<float>& a, float f);
vector<vector<float>> to_col_matrix(const vector<float>& arr);
vector<vector<float>> mat_transpose(const vector<vector<float>>& arr);
vector<vector<float>> mat_mult(const vector<vector<float>>& a, const vector<vector<float>>& b);
vector<float> mat_vec_mult(const vector<vector<float>>& A, const vector<float>& x);
int argmax(const vector<float>& v);
