#pragma once

#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <stdexcept>

#include "./math_functions.h"
#include "./ml_functions.h"



enum class Split { Train, Val };


class TextDataset {
private:
    std::unordered_map<char, int> stoi;
    std::unordered_map<int, char> itos;
    std::string stuff;
    std::vector<int> train_data;
    std::vector<int> val_data;

    std::seed_seq batch_seq{1337u, 123u};
    std::mt19937 gen{batch_seq};

public:
    void read_shi(const std::string filename, const int num_chars);
    std::vector<int> encode_vocab(const std::string& str);
    std::string decode_vocab(const std::vector<int>& arr);
    void data(const float div);
    std::pair<std::vector<std::vector<int>>, std::vector<std::vector<int>>>get_batch(Split split);
    int get_vocab_size();
};


class BigramModel{
private:
    //
    Matrix token_embedding_table;
    int vocab_size;

    std::seed_seq weight_seq{1337u, 456u};
    std::mt19937 weight_gen{weight_seq}; //for weights of token embedding table

public:
    //
    explicit BigramModel(int vocab_size);
    
    vector<vector<vector<float>>> forward(const vector<vector<int>>& idx);
    pair<vector<vector<vector<float>>>, float> forward(const vector<vector<int>>& idx, const vector<vector<int>>& targets);

    float batch_cross_entropy(const vector<vector<vector<float>>>& logits, const vector<vector<int>>& targets);
    Matrix backward(const vector<vector<int>>& idx, const vector<vector<int>>& targets,const vector<vector<vector<float>>>& logits) const;
    void step(const Matrix& grads, float learning_rate);
    vector<vector<int>> generate(const vector<vector<int>>& idx, const int max_new_tokens);
    void train(TextDataset& dataset,int max_iters,float learning_rate);
};
